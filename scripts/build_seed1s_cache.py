"""Build the SEED 1s DE feature cache used by DH-GAT.

Expected input folder: official SEED `ExtractedFeatures_1s` directory containing
45 subject/session .mat files and `label.mat`.

Example:
    python scripts/build_seed1s_cache.py \
        --feature-folder /path/to/ExtractedFeatures_1s \
        --output-cache cache/v4_loso_cache_DE_movingAve_pad265_pernode0.pt \
        --mode movingAve \
        --pad-len 265
"""

from __future__ import annotations

import argparse
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch


def parse_subject_id_from_filename(path: str) -> int | None:
    """Parse subject id from names like `1_20131027.mat`."""
    base = os.path.basename(path)
    match = re.match(r"^(\d+)_", base)
    return int(match.group(1)) if match else None


def load_label_mat(label_path: str) -> np.ndarray:
    data = sio.loadmat(label_path)
    if "label" not in data:
        raise ValueError(f"{label_path} does not contain key 'label'.")

    labels = np.array(data["label"]).reshape(-1)
    if labels.shape[0] != 15:
        raise ValueError(f"Expected 15 trial labels, got shape {labels.shape}.")

    mapping = {-1: 0, 0: 1, 1: 2}
    try:
        return np.array([mapping[int(v)] for v in labels.tolist()], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Unexpected label value: {exc.args[0]}") from exc


def find_trial_key(mat_dict: dict, mode: str, trial: int) -> str:
    """Find the DE key for one trial in a SEED extracted-feature .mat file."""
    keys = list(mat_dict.keys())
    candidates = [
        f"de_{mode}{trial}",
        f"de{mode}{trial}",
        f"de_{mode}{trial:02d}",
        f"de{mode}{trial:02d}",
        f"de_{mode}_{trial}",
        f"de{mode}_{trial}",
    ]

    for candidate in candidates:
        if candidate in mat_dict:
            return candidate

    lower_map = {key.lower(): key for key in keys}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    trial_suffix = str(trial)
    for key in keys:
        key_lower = key.lower()
        if "de" in key_lower and mode.lower() in key_lower and key_lower.endswith(trial_suffix):
            return key

    raise KeyError(f"Could not find DE key for trial {trial}. Example keys: {keys[:25]}")


def pad_or_crop(x: np.ndarray, pad_len: int) -> np.ndarray:
    """Convert one trial from (62, Ti, 5) to (62, pad_len, 5)."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {x.shape}.")

    channels, time_steps, bands = x.shape
    if channels != 62 or bands != 5:
        raise ValueError(f"Expected shape (62, Ti, 5), got {x.shape}.")

    if time_steps == pad_len:
        return x
    if time_steps > pad_len:
        return x[:, :pad_len, :]

    out = np.zeros((62, pad_len, 5), dtype=x.dtype)
    out[:, :time_steps, :] = x
    return out


def build_cache_from_mat(feature_folder: str, mode: str, pad_len: int):
    label_path = os.path.join(feature_folder, "label.mat")
    if not os.path.isfile(label_path):
        raise FileNotFoundError(f"label.mat not found in {feature_folder}")

    labels15 = load_label_mat(label_path)
    mat_files = sorted(
        path for path in Path(feature_folder).glob("*.mat") if path.name != "label.mat"
    )
    if not mat_files:
        raise FileNotFoundError(f"No .mat files found in {feature_folder}")

    by_subject: dict[int, list[Path]] = defaultdict(list)
    for path in mat_files:
        subject_id = parse_subject_id_from_filename(str(path))
        if subject_id is not None:
            by_subject[subject_id].append(path)

    subjects = sorted(by_subject.keys())
    expected_subjects = list(range(1, 16))
    if subjects != expected_subjects:
        raise ValueError(f"Expected subjects 1..15, found {subjects}.")

    x_list, y_list = [], []
    meta_subject, meta_session, meta_trial = [], [], []

    start_time = time.time()
    for subject_id in expected_subjects:
        session_files = sorted(by_subject[subject_id])
        if len(session_files) != 3:
            raise ValueError(
                f"Expected 3 session files for subject {subject_id}, got {len(session_files)}."
            )

        for session_id, file_path in enumerate(session_files):
            mat = sio.loadmat(file_path)
            for trial in range(1, 16):
                key = find_trial_key(mat, mode=mode, trial=trial)
                arr = np.asarray(mat[key], dtype=np.float32)
                arr = pad_or_crop(arr, pad_len=pad_len)
                arr = arr.reshape(62, -1)

                x_list.append(arr)
                y_list.append(labels15[trial - 1])
                meta_subject.append(subject_id)
                meta_session.append(session_id)
                meta_trial.append(trial)

    x = torch.tensor(np.stack(x_list, axis=0), dtype=torch.float32)
    y = torch.tensor(np.asarray(y_list, dtype=np.int64), dtype=torch.long)
    meta = {
        "subj": torch.tensor(np.asarray(meta_subject, dtype=np.int64), dtype=torch.long),
        "sess": torch.tensor(np.asarray(meta_session, dtype=np.int64), dtype=torch.long),
        "trial": torch.tensor(np.asarray(meta_trial, dtype=np.int64), dtype=torch.long),
    }

    return x, y, meta, time.time() - start_time


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SEED 1s DE cache for DH-GAT.")
    parser.add_argument("--feature-folder", required=True, help="Path to ExtractedFeatures_1s")
    parser.add_argument("--output-cache", required=True, help="Output .pt cache path")
    parser.add_argument("--mode", choices=["movingAve", "LDS"], default="movingAve")
    parser.add_argument("--pad-len", type=int, default=265)
    args = parser.parse_args()

    print(f"Building cache from: {args.feature_folder}")
    print(f"DE mode: {args.mode} | PAD_LEN: {args.pad_len}")

    x, y, meta, elapsed = build_cache_from_mat(args.feature_folder, args.mode, args.pad_len)

    output_path = Path(args.output_cache)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"X": x, "y": y, "meta": meta}, output_path)

    print(f"Built X: {tuple(x.shape)} | y: {tuple(y.shape)} | time(sec): {elapsed:.2f}")
    print(f"Saved cache: {output_path}")

    subject_np = meta["subj"].numpy()
    counts = [(s, int((subject_np == s).sum())) for s in range(1, 16)]
    print("Subject counts:", counts)

    if tuple(x.shape) != (675, 62, args.pad_len * 5):
        raise RuntimeError(f"Unexpected X shape: {tuple(x.shape)}")
    if any(count != 45 for _, count in counts):
        raise RuntimeError("Each subject should have exactly 45 samples.")


if __name__ == "__main__":
    main()
