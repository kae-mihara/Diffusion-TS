"""
PyTorch Dataset and DataLoader utilities for the Daphnet Freezing of Gait (FoG) dataset,
adapted for Diffusion-TS training and classifier-guided conditional sampling.

Source files: <data_root>/*.npy
Each file shape: (N, T, 10) — T=256 (4 s @ 64 Hz), last column is the annotation.

Annotations:
    0 — unannotated (excluded)
    1 — normal walking  → binary label 0
    2 — freeze of gait  → binary label 1

Diffusion-TS interface contract (engine/solver.py and main.py):
    dataset.window      – sequence length T
    dataset.var_num     – number of sensor channels C (= 9)
    dataset.auto_norm   – True when data lives in [-1, 1]
    dataset.sample_num  – number of windows in the training pool
    dataset.shift_period(period)  – toggle 'train' / 'test' mode
    dataset.unnormalize(sq)       – inverse-transform to sensor scale
    dataset[i]  – returns x        in 'train' mode (diffusion training)
               – returns (x, y)   in 'test'  mode (classifier training)
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Generator, List, Mapping, Optional, Tuple, Union

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "FoGDataset",
    "get_loso_dataload_info",
    "loso_iterator",
]

_LABEL_COL = -1   # annotation column index in the raw npy array
_N_SENSOR  = 9    # sensor channels = all columns except the last


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #

def _subject_id(filename: str) -> str:
    """'S03R02_4_1.npy' → '03'"""
    m = re.search(r"S(\d+)R", filename)
    if m is None:
        raise ValueError(f"Cannot parse subject from filename: {filename}")
    return f"{int(m.group(1)):02d}"


def _window_label(ann_row: np.ndarray, min_annotated_frac: float) -> Tuple[int, bool]:
    non_zero = ann_row[ann_row > 0]
    if len(non_zero) == 0 or len(non_zero) / len(ann_row) < min_annotated_frac:
        return 0, False
    fog_frac = np.sum(ann_row == 2) / len(ann_row)
    return int(fog_frac > 0.1), True


def _process_file(path: Path, min_annotated_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    raw         = np.load(path).astype(np.float32)   # (N, T, 10)
    annotations = raw[:, :, _LABEL_COL]              # (N, T)
    features    = raw[:, :, :_N_SENSOR]              # (N, T, 9)

    labels = np.empty(len(raw), dtype=np.int64)
    valid  = np.zeros(len(raw), dtype=bool)
    for i in range(len(raw)):
        lbl, ok   = _window_label(annotations[i], min_annotated_frac)
        labels[i] = lbl
        valid[i]  = ok
    return features[valid], labels[valid]


def _load_all_subjects(
    data_dir: Union[str, Path],
    min_annotated_frac: float,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    data_dir = Path(data_dir)
    buckets: Dict[str, Tuple[List, List]] = {}
    for path in sorted(data_dir.glob("*.npy")):
        subj = _subject_id(path.name)
        feats, lbls = _process_file(path, min_annotated_frac)
        if subj not in buckets:
            buckets[subj] = ([], [])
        buckets[subj][0].append(feats)
        buckets[subj][1].append(lbls)
    return {
        subj: (np.concatenate(f, 0), np.concatenate(l, 0))
        for subj, (f, l) in buckets.items()
    }


# --------------------------------------------------------------------------- #
# Dataset class
# --------------------------------------------------------------------------- #

class FoGDataset(Dataset):
    """
    Diffusion-TS compatible dataset for the Daphnet FoG corpus.

    Loads all npy files under data_root, holds out test_subject for
    evaluation, and fits a MinMaxScaler on the training pool.

    Both diffusion-model training and classifier training operate on the
    training pool data.  shift_period('test') keeps the same windows but
    adds labels to __getitem__ so the classifier can be trained with
    cross-entropy.

    Args:
        data_root:          Directory containing the *.npy sliding-window files.
        window:             Accepted for API symmetry; actual window length is
                            read from the npy files (256).
        neg_one_to_one:     Map [0, 1] → [-1, 1] after MinMaxScaler.  Must be
                            True for the diffusion model to work correctly.
        period:             'train' → __getitem__ returns only x.
                            'test'  → __getitem__ returns (x, y).
        test_subject:       Zero-padded subject ID held out from training
                            (e.g. '01').  The scaler is fit without this
                            subject.
        min_annotated_frac: Minimum fraction of annotated timesteps required
                            to include a window.
        output_dir:         Directory for saving outputs; injected at runtime
                            by build_dataloader.py from args.save_dir.
        window:             Expected sequence length; validated against the
                            actual window length read from the npy files.
    """

    def __init__(
        self,
        data_root:          Union[str, Path],
        window:             int   = 256,
        neg_one_to_one:     bool  = True,
        period:             str   = 'train',
        test_subject:       str   = '01',
        min_annotated_frac: float = 0.5,
        output_dir:         str   = './OUTPUT',
        preprocessing_state: Optional[Mapping[str, Any]] = None,
        robust_clipping:     Optional[Mapping[str, Any]] = None,
    ) -> None:
        assert period in ('train', 'test'), "period must be 'train' or 'test'"
        os.makedirs(output_dir, exist_ok=True)
        test_subject = f"{int(test_subject):02d}"

        all_data = _load_all_subjects(data_root, min_annotated_frac)
        if test_subject not in all_data:
            raise ValueError(
                f"test_subject '{test_subject}' not found. "
                f"Available: {sorted(all_data)}"
            )

        # Build training pool (all subjects except test_subject)
        train_f, train_l = [], []
        for subj, (feats, lbls) in all_data.items():
            if subj != test_subject:
                train_f.append(feats)
                train_l.append(lbls)

        pool_feats = np.concatenate(train_f, axis=0)   # (N_tr, T, C)
        pool_lbls  = np.concatenate(train_l, axis=0)   # (N_tr,)
        N, T, C    = pool_feats.shape
        assert T == window, (
            f"npy window length {T} does not match config window={window}"
        )

        # Diffusion-TS required attributes
        self.window     = T
        self.var_num    = C
        self.auto_norm  = neg_one_to_one
        self.sample_num = N
        self.period     = period

        # Fit on the training pool for a new run. During checkpoint sampling,
        # restore the exact training-time clipping/scaler state before normalizing data.
        if preprocessing_state is None:
            self.robust_clipping = self._validate_robust_clipping(
                robust_clipping,
                expected_subject=test_subject,
                expected_var_num=C,
            )
            fit_feats = self._apply_clipping(pool_feats)
            self.scaler = MinMaxScaler()
            self.scaler.fit(fit_feats.reshape(-1, C))
        else:
            saved_clipping = preprocessing_state.get("robust_clipping")
            self.robust_clipping = self._validate_robust_clipping(
                saved_clipping,
                expected_subject=test_subject,
                expected_var_num=C,
            )
            requested_clipping = self._validate_robust_clipping(
                robust_clipping,
                expected_subject=test_subject,
                expected_var_num=C,
            )
            if requested_clipping is not None and requested_clipping != self.robust_clipping:
                raise ValueError(
                    "Requested robust clipping does not match the preprocessing checkpoint."
                )
            self.scaler = self._scaler_from_state(
                preprocessing_state,
                expected_subject=test_subject,
                expected_window=T,
                expected_var_num=C,
                expected_auto_norm=neg_one_to_one,
            )

        # Normalized training pool — used by both diffusion and classifier
        self.samples = self._apply_norm(pool_feats)    # (N, T, C)
        self.labels  = pool_lbls.astype(np.int64)      # (N,)

        # Normalized test-subject data — for external held-out evaluation
        test_feats, test_lbls = all_data[test_subject]
        self.test_samples = self._apply_norm(test_feats)
        self.test_labels  = test_lbls.astype(np.int64)
        self.test_subject = test_subject

    @staticmethod
    def _validate_robust_clipping(
        state: Optional[Mapping[str, Any]],
        expected_subject: str,
        expected_var_num: int,
    ) -> Optional[dict]:
        if state is None:
            return None
        required = {
            "schema_version", "method", "held_out_subject", "channels",
            "lower_bounds_mg", "upper_bounds_mg",
        }
        missing = sorted(required.difference(state))
        if missing:
            raise ValueError(f"Incomplete robust_clipping; missing: {missing}")
        if int(state["schema_version"]) != 1:
            raise ValueError(
                f"Unsupported robust_clipping schema: {state['schema_version']}"
            )
        if state["method"] != "per-channel-winsorization":
            raise ValueError(f"Unsupported robust clipping method: {state['method']}")
        held_out_subject = f"{int(state['held_out_subject']):02d}"
        if held_out_subject != expected_subject:
            raise ValueError(
                "Robust clipping held-out subject mismatch: "
                f"state={held_out_subject}, requested={expected_subject}"
            )
        channels = list(state["channels"])
        if len(channels) != expected_var_num:
            raise ValueError("Robust clipping channel count mismatch")
        lower = np.asarray(state["lower_bounds_mg"], dtype=np.float64)
        upper = np.asarray(state["upper_bounds_mg"], dtype=np.float64)
        if lower.shape != (expected_var_num,) or upper.shape != (expected_var_num,):
            raise ValueError("Robust clipping bound shape mismatch")
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("Robust clipping bounds must be finite")
        if not np.all(lower < upper):
            raise ValueError("Robust clipping lower bounds must be below upper bounds")
        canonical = dict(state)
        canonical["held_out_subject"] = held_out_subject
        canonical["channels"] = channels
        canonical["lower_bounds_mg"] = lower.astype(float).tolist()
        canonical["upper_bounds_mg"] = upper.astype(float).tolist()
        return canonical

    @staticmethod
    def _scaler_from_state(
        state: Mapping[str, Any],
        expected_subject: str,
        expected_window: int,
        expected_var_num: int,
        expected_auto_norm: bool,
    ) -> MinMaxScaler:
        """Reconstruct a fitted MinMaxScaler saved with a model checkpoint."""
        required = {
            "version", "test_subject", "window", "var_num", "auto_norm",
            "feature_range", "scale_", "min_", "data_min_", "data_max_",
            "data_range_", "n_features_in_", "n_samples_seen_",
        }
        missing = sorted(required.difference(state))
        if missing:
            raise ValueError(f"Incomplete preprocessing_state; missing: {missing}")
        if int(state["version"]) not in (1, 2):
            raise ValueError(f"Unsupported preprocessing_state version: {state['version']}")
        checks = {
            "test_subject": (f"{int(state['test_subject']):02d}", expected_subject),
            "window": (int(state["window"]), expected_window),
            "var_num": (int(state["var_num"]), expected_var_num),
            "auto_norm": (bool(state["auto_norm"]), expected_auto_norm),
        }
        mismatches = [f"{key}: checkpoint={actual!r}, requested={expected!r}"
                      for key, (actual, expected) in checks.items()
                      if actual != expected]
        if mismatches:
            raise ValueError("Preprocessing state mismatch: " + "; ".join(mismatches))

        feature_range = tuple(float(v) for v in state["feature_range"])
        scaler = MinMaxScaler(feature_range=feature_range)
        for attr in ("scale_", "min_", "data_min_", "data_max_", "data_range_"):
            value = np.asarray(state[attr], dtype=np.float64)
            if value.shape != (expected_var_num,):
                raise ValueError(
                    f"Invalid {attr} shape {value.shape}; expected ({expected_var_num},)"
                )
            setattr(scaler, attr, value)
        scaler.n_features_in_ = int(state["n_features_in_"])
        scaler.n_samples_seen_ = int(state["n_samples_seen_"])
        if scaler.n_features_in_ != expected_var_num:
            raise ValueError(
                f"Scaler has {scaler.n_features_in_} features; expected {expected_var_num}"
            )
        return scaler

    def get_preprocessing_state(self) -> dict:
        """Return a torch/json-serializable snapshot of the fitted scaler."""
        state = {
            "version": 2 if self.robust_clipping is not None else 1,
            "test_subject": self.test_subject,
            "window": int(self.window),
            "var_num": int(self.var_num),
            "auto_norm": bool(self.auto_norm),
            "feature_range": [float(v) for v in self.scaler.feature_range],
            "scale_": self.scaler.scale_.astype(float).tolist(),
            "min_": self.scaler.min_.astype(float).tolist(),
            "data_min_": self.scaler.data_min_.astype(float).tolist(),
            "data_max_": self.scaler.data_max_.astype(float).tolist(),
            "data_range_": self.scaler.data_range_.astype(float).tolist(),
            "n_features_in_": int(self.scaler.n_features_in_),
            "n_samples_seen_": int(self.scaler.n_samples_seen_),
        }
        if self.robust_clipping is not None:
            state["robust_clipping"] = self.robust_clipping
        return state

    # ------------------------------------------------------------------ #
    # Normalization
    # ------------------------------------------------------------------ #

    def _apply_clipping(self, data: np.ndarray) -> np.ndarray:
        if self.robust_clipping is None:
            return data
        lower = np.asarray(self.robust_clipping["lower_bounds_mg"], dtype=np.float64)
        upper = np.asarray(self.robust_clipping["upper_bounds_mg"], dtype=np.float64)
        return np.clip(data, lower, upper).astype(np.float32, copy=False)

    def _apply_norm(self, data: np.ndarray) -> np.ndarray:
        data = self._apply_clipping(data)
        N, T, C = data.shape
        flat = self.scaler.transform(data.reshape(-1, C))
        if self.auto_norm:
            flat = flat * 2 - 1
        return flat.reshape(N, T, C).astype(np.float32)

    def normalize(self, sq: np.ndarray) -> np.ndarray:
        sq = self._apply_clipping(sq)
        shape = sq.shape
        flat  = self.scaler.transform(sq.reshape(-1, self.var_num))
        if self.auto_norm:
            flat = flat * 2 - 1
        return flat.reshape(shape).astype(np.float32)

    def unnormalize(self, sq: np.ndarray) -> np.ndarray:
        """Inverse-transform model outputs to original sensor scale."""
        shape = sq.shape
        flat  = sq.reshape(-1, self.var_num).astype(np.float64)
        if self.auto_norm:
            flat = (flat + 1) * 0.5
        return self.scaler.inverse_transform(flat).reshape(shape).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Diffusion-TS interface
    # ------------------------------------------------------------------ #

    def shift_period(self, period: str) -> None:
        """
        Toggle 'train' / 'test' mode.

        Called automatically by Trainer.train_classfier() to enable label
        return from the training-pool dataloader.
        """
        assert period in ('train', 'test'), "period must be 'train' or 'test'"
        self.period = period

    # ------------------------------------------------------------------ #
    # Standard Dataset API
    # ------------------------------------------------------------------ #

    def __len__(self) -> int:
        return self.sample_num

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.samples[idx])        # (T, C) float32
        if self.period == 'test':
            return x, torch.tensor(self.labels[idx])
        return x


# --------------------------------------------------------------------------- #
# LOSO helpers (programmatic use, bypasses config system)
# --------------------------------------------------------------------------- #

def get_loso_dataload_info(
    data_root:      Union[str, Path],
    test_subject:   str,
    batch_size:     int   = 128,
    num_workers:    int   = 0,
    neg_one_to_one: bool  = True,
    min_annotated_frac: float = 0.5,
) -> Tuple[dict, DataLoader]:
    """
    Build Diffusion-TS compatible dataload_info for one LOSO fold.

    Returns:
        train_dataload_info – {'dataloader': ..., 'dataset': ...}
        test_loader         – DataLoader over the held-out subject (period='test')
    """
    train_dataset = FoGDataset(
        data_root=data_root,
        neg_one_to_one=neg_one_to_one,
        period='train',
        test_subject=test_subject,
        min_annotated_frac=min_annotated_frac,
    )

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(train_dataset.test_samples),
            torch.from_numpy(train_dataset.test_labels),
        ),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return {'dataloader': train_loader, 'dataset': train_dataset}, test_loader


def loso_iterator(
    data_root:          Union[str, Path] = "Data/datasets/fog_data",
    batch_size:         int   = 128,
    num_workers:        int   = 0,
    neg_one_to_one:     bool  = True,
    min_annotated_frac: float = 0.5,
) -> Generator[Tuple[str, dict, DataLoader], None, None]:
    """
    Iterate over all LOSO folds.

    Yields:
        (test_subject, train_dataload_info, test_loader)
    """
    all_data = _load_all_subjects(data_root, min_annotated_frac)
    for test_subject in sorted(all_data.keys()):
        train_info, test_loader = get_loso_dataload_info(
            data_root, test_subject, batch_size, num_workers,
            neg_one_to_one, min_annotated_frac,
        )
        yield test_subject, train_info, test_loader
