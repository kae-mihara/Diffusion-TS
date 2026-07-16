import importlib.util
from pathlib import Path

import numpy as np
import pytest
from Utils.Data_utils.FoGDataset import FoGDataset


def _write_subject(root: Path, subject: int, value: float) -> None:
    data = np.empty((2, 4, 10), dtype=np.float32)
    data[:, :, :9] = value
    data[:, :, 9] = 1
    data[1, :, 9] = 2
    np.save(root / f"S{subject:02d}R01_4_1.npy", data)


def test_checkpoint_scaler_roundtrip_and_fold_validation(tmp_path):
    for subject, value in ((1, 100.0), (2, 0.0), (3, 10.0)):
        _write_subject(tmp_path, subject, value)

    dataset = FoGDataset(
        data_root=tmp_path,
        window=4,
        test_subject="01",
        output_dir=str(tmp_path / "out"),
    )
    state = dataset.get_preprocessing_state()

    assert state["test_subject"] == "01"
    assert state["data_min_"] == [0.0] * 9
    assert state["data_max_"] == [10.0] * 9

    restored = FoGDataset(
        data_root=tmp_path,
        window=4,
        test_subject="1",
        output_dir=str(tmp_path / "restored"),
        preprocessing_state=state,
    )
    np.testing.assert_allclose(restored.scaler.scale_, dataset.scaler.scale_)
    np.testing.assert_allclose(
        restored.unnormalize(restored.samples),
        dataset.unnormalize(dataset.samples),
    )

    with pytest.raises(ValueError, match="Preprocessing state mismatch"):
        FoGDataset(
            data_root=tmp_path,
            window=4,
            test_subject="02",
            output_dir=str(tmp_path / "wrong-fold"),
            preprocessing_state=state,
        )


def test_sample_name_subject_resolution():
    module_path = Path(__file__).resolve().parents[1] / "conditional_sample.py"
    spec = importlib.util.spec_from_file_location("conditional_sample", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._resolve_test_subject("fog_s02", None) == "02"
    assert module._resolve_test_subject("fog_s02_c7", "2") == "02"
    with pytest.raises(ValueError, match="Fold mismatch"):
        module._resolve_test_subject("fog_s02", "03")


def test_guidance_telemetry_summarizes_calls_without_changing_values():
    module_path = Path(__file__).resolve().parents[1] / "conditional_sample.py"
    spec = importlib.util.spec_from_file_location("conditional_sample_telemetry", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    records = [
        {
            "timestep": module.torch.tensor(900),
            "raw_l2": None,
            "scaled_l2": None,
        },
        {
            "timestep": module.torch.tensor(100),
            "raw_l2": module.torch.tensor([1.0, 2.0]),
            "scaled_l2": module.torch.tensor([10.0, 20.0]),
        },
    ]
    telemetry = module._build_guidance_telemetry(
        records,
        target_class=1,
        scale=10,
        t_max=500,
        sampling_timesteps=200,
        diffusion_timesteps=1000,
    )

    assert telemetry["sampler_regime"] == "fast"
    assert telemetry["total_cond_fn_calls"] == 2
    assert telemetry["guided_cond_fn_calls"] == 1
    assert telemetry["skipped_cond_fn_calls"] == 1
    assert telemetry["raw_gradient_l2"]["mean"] == pytest.approx(1.5)
    assert telemetry["scaled_gradient_l2"]["mean"] == pytest.approx(15.0)
    assert telemetry["steps"][0]["guided"] is False
    assert telemetry["steps"][1]["raw_gradient_l2_mean"] == pytest.approx(1.5)


def test_robust_clipping_is_saved_restored_and_applied_before_scaling(tmp_path):
    for subject, value in ((1, 100.0), (2, 0.0), (3, 10.0)):
        _write_subject(tmp_path, subject, value)
    clipping = {
        "schema_version": 1,
        "method": "per-channel-winsorization",
        "held_out_subject": "01",
        "channels": [f"channel_{index}" for index in range(9)],
        "lower_bounds_mg": [-5.0] * 9,
        "upper_bounds_mg": [5.0] * 9,
    }

    dataset = FoGDataset(
        data_root=tmp_path,
        window=4,
        test_subject="01",
        output_dir=str(tmp_path / "robust"),
        robust_clipping=clipping,
    )
    state = dataset.get_preprocessing_state()

    assert state["version"] == 2
    assert state["data_min_"] == [0.0] * 9
    assert state["data_max_"] == [5.0] * 9
    assert state["robust_clipping"]["upper_bounds_mg"] == [5.0] * 9
    np.testing.assert_allclose(dataset.test_samples, 1.0)

    restored = FoGDataset(
        data_root=tmp_path,
        window=4,
        test_subject="01",
        output_dir=str(tmp_path / "robust-restored"),
        preprocessing_state=state,
    )
    np.testing.assert_allclose(restored.samples, dataset.samples)
    assert restored.get_preprocessing_state() == state

    wrong = {**clipping, "upper_bounds_mg": [6.0] * 9}
    with pytest.raises(ValueError, match="does not match"):
        FoGDataset(
            data_root=tmp_path,
            window=4,
            test_subject="01",
            output_dir=str(tmp_path / "robust-wrong"),
            preprocessing_state=state,
            robust_clipping=wrong,
        )
