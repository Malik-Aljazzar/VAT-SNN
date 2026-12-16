"""
Builds Dataset_har.tsds from the raw UCI HAR data (UCI no. 240) in dataset/raw/har.

The raw "Inertial Signals" are 9 channels with 128 samples per window (2.56 s at 50 Hz). This script
- keeps the official test split (9 subjects) unchanged,
- splits the official training split by subject into training and validation, because neighbouring windows
  overlap by 50 % and a split by window would leak into the validation score,
- halves the length to 64 steps by averaging every pair of samples (no interpolation),
- min-max scales every channel to 0 … 1 with the minimum and maximum of the training split only,
- stores everything in the .tsds format of FlexSpike plus a few extra keys (channel/class names, scaling, subjects).

Run from anywhere: python -I build_har_tsds.py
"""

from pathlib import Path

import numpy as np
import torch

# this file lies in VAT_SNN/dataset
DATASET_DIR = Path(__file__).resolve().parent
# unpacked UCI download, ignored by git
RAW_DIR = DATASET_DIR / "raw" / "har" / "UCI HAR Dataset"
# output file next to the .ds files
OUT_FILE = DATASET_DIR / "Dataset_har.tsds"

# fixed channel order: total acceleration (with gravity, in g), body acceleration (gravity removed, in g),
# angular velocity (in rad/s), each x/y/z
CHANNELS = ["total_acc_x", "total_acc_y", "total_acc_z",
            "body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z"]
# number of the 21 training subjects that go into the validation split
N_VALID_SUBJECTS = 4
# seed for choosing the validation subjects
SEED = 0
# target number of time steps per window
N_LENGTH = 64


def load_split(split):
    """
    Reads one official split of the raw data.

    Args:
        split: "train" or "test".

    Returns:
        X of shape (N, 9, 128) as float32, class index y of shape (N,) as int64 (0 … 5), subject id of shape (N,).
    """
    # folder with the raw signal files of this split
    signal_dir = RAW_DIR / split / "Inertial Signals"
    # every file holds one channel: one window per line, 128 values per window
    signals = [np.loadtxt(signal_dir / f"{channel}_{split}.txt", dtype=np.float32) for channel in CHANNELS]
    # stack the channels into (N, 9, 128)
    X = np.stack(signals, axis=1)
    # activity labels are 1 … 6 in the file, shift them to 0 … 5
    y = np.loadtxt(RAW_DIR / split / f"y_{split}.txt", dtype=np.int64) - 1
    # subject id (1 … 30) of every window
    subject = np.loadtxt(RAW_DIR / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subject


def halve_length(X):
    """
    Averages every pair of neighbouring samples, 128 -> 64 steps.

    Args:
        X: Array of shape (N, C, 128).

    Returns:
        Array of shape (N, C, 64).
    """
    # group the time axis into pairs and average each pair
    return X.reshape(X.shape[0], X.shape[1], N_LENGTH, -1).mean(axis=3)


def main():
    # official training split (21 subjects) and test split (9 subjects)
    X_learn, y_learn, subject_learn = load_split("train")
    X_test, y_test, subject_test = load_split("test")

    # shorten both splits to 64 steps
    X_learn = halve_length(X_learn)
    X_test = halve_length(X_test)

    # pick the validation subjects reproducibly from the training subjects
    rng = np.random.default_rng(SEED)
    # all subject ids of the official training split
    learn_subjects = np.unique(subject_learn)
    # sorted ids of the subjects moved to validation
    valid_subjects = np.sort(rng.choice(learn_subjects, N_VALID_SUBJECTS, replace=False))
    # mask of windows that belong to a validation subject
    is_valid = np.isin(subject_learn, valid_subjects)

    # training split = training subjects without the validation subjects
    X_train, y_train, subject_train = X_learn[~is_valid], y_learn[~is_valid], subject_learn[~is_valid]
    # validation split = windows of the validation subjects
    X_valid, y_valid, subject_valid = X_learn[is_valid], y_learn[is_valid], subject_learn[is_valid]

    # per-channel minimum and maximum, taken from the training split only
    channel_min = X_train.min(axis=(0, 2))
    channel_max = X_train.max(axis=(0, 2))

    def scale(X):
        # map every channel to 0 … 1 with the training statistics; validation/test may slightly leave this range
        return (X - channel_min[None, :, None]) / (channel_max - channel_min)[None, :, None]

    # class names in index order, second column of activity_labels.txt
    class_names = [line.split()[1] for line in (RAW_DIR / "activity_labels.txt").read_text().splitlines() if line]

    # .tsds dict: same keys as the FlexSpike files plus metadata
    data = {
        "name": "har",
        "X_train": torch.from_numpy(scale(X_train)).float(), "y_train": torch.from_numpy(y_train),
        "X_valid": torch.from_numpy(scale(X_valid)).float(), "y_valid": torch.from_numpy(y_valid),
        "X_test": torch.from_numpy(scale(X_test)).float(), "y_test": torch.from_numpy(y_test),
        "n_train": len(y_train), "n_valid": len(y_valid), "n_test": len(y_test),
        "n_channel": len(CHANNELS), "n_feature": len(CHANNELS), "n_length": N_LENGTH,
        "n_class": len(class_names),
        # metadata, not part of the FlexSpike format
        "channel_names": CHANNELS, "class_names": class_names,
        "channel_min": torch.from_numpy(channel_min), "channel_max": torch.from_numpy(channel_max),
        "valid_subjects": valid_subjects.tolist(),
        "subject_train": torch.from_numpy(subject_train), "subject_valid": torch.from_numpy(subject_valid),
        "subject_test": torch.from_numpy(subject_test),
    }
    # write the pickled dict
    torch.save(data, OUT_FILE)

    # short summary for checking
    print(f"wrote {OUT_FILE.name}, validation subjects {valid_subjects.tolist()}")
    for split in ("train", "valid", "test"):
        # tensor and class counts of this split
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        print(f"  {split}: {tuple(X.shape)}, range {X.min():.3f} to {X.max():.3f}, "
              f"class counts {torch.bincount(y, minlength=len(class_names)).tolist()}")


if __name__ == "__main__":
    main()
