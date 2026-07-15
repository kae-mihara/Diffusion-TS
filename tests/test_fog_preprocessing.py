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
