"""
Loads the datasets from VAT_SNN/dataset and wraps them into DataLoaders. Two formats exist:
- Dataset_<name>.ds: tabular, one static feature vector per row, X of shape (n, n_feature).
- Dataset_<name>.tsds: time series, one window of n_channel signals with n_length steps per row, X of shape
  (n, n_channel, n_length). n_feature equals n_channel, so the number of network inputs is n_feature in both cases.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

# folder with the .ds and .tsds files: this file lies in VAT_SNN/snn/lif/src, so three levels up is VAT_SNN
DATASET_DIR = Path(__file__).resolve().parents[3] / "dataset"


@dataclass
class DatasetSplits:
    """
    Training, validation and test split of one dataset. Every label is a class index 0 … n_class - 1. Tabular features
    are min-max scaled to 0 … 1; time series are min-max scaled per channel with the training statistics, so validation
    and test may slightly leave 0 … 1.
    """

    # dataset name, e.g. "vertebralcolumn3clases" or "har"
    name: str
    # number of network inputs: features of a tabular dataset, channels of a time series
    n_feature: int
    # number of classes
    n_class: int
    # features of the training split, shape (n_train, n_feature) or (n_train, n_feature, n_length)
    X_train: torch.Tensor
    # class index of every training row, shape (n_train,)
    y_train: torch.Tensor
    # features and labels of the validation split
    X_valid: torch.Tensor
    y_valid: torch.Tensor
    # features and labels of the test split
    X_test: torch.Tensor
    y_test: torch.Tensor
    # number of time steps of a time series, None for a tabular dataset
    n_length: int | None = None
    # class names in index order, only stored in the .tsds files (None for .ds)
    class_names: list | None = None

    @property
    def is_time_series(self):
        # a time series has its own time axis, a tabular dataset does not
        return self.n_length is not None

    def splits(self):
        """
        Returns:
            Dict from split name ("training", "validation", "test") to the pair (X, y).
        """
        # the three splits under readable names
        return {"training": (self.X_train, self.y_train),
                "validation": (self.X_valid, self.y_valid),
                "test": (self.X_test, self.y_test)}


def load_dataset(name):
    """
    Reads Dataset_<name>.ds (tabular, prepared in the PSNN repository with a 60/20/20 split) or, if that does not exist,
    Dataset_<name>.tsds (time series, e.g. built by VAT_SNN/dataset/build_har_tsds.py). Both are pickled dicts with the
    same split keys; the .tsds files additionally hold n_length and class_names.

    Args:
        name: Dataset name, e.g. "acuteinflammation" or "har".

    Returns:
        DatasetSplits with float32 features and int64 labels.

    Raises:
        FileNotFoundError: If neither file exists.
    """
    # tabular file first, then the time series file
    candidates = [DATASET_DIR / f"Dataset_{name}.ds", DATASET_DIR / f"Dataset_{name}.tsds"]
    # first candidate that exists, None if there is none
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    # no file of this name in either format
    if path is None:
        raise FileNotFoundError(f"no Dataset_{name}.ds or Dataset_{name}.tsds in {DATASET_DIR}")
    # the file is a pickled dict, not just tensors, so weights_only must be off
    data = torch.load(path, weights_only=False)
    # time axis only in the .tsds files
    n_length = int(data["n_length"]) if path.suffix == ".tsds" else None
    # copy the fields we need, features as float32 and labels as int64 (the type cross entropy expects)
    return DatasetSplits(name=name, n_feature=int(data["n_feature"]), n_class=int(data["n_class"]),
                         X_train=data["X_train"].float(), y_train=data["y_train"].long(),
                         X_valid=data["X_valid"].float(), y_valid=data["y_valid"].long(),
                         X_test=data["X_test"].float(), y_test=data["y_test"].long(),
                         n_length=n_length, class_names=data.get("class_names"))


def build_train_loader(splits, batch_size, seed):
    """
    DataLoader over the training split that shuffles the rows in every epoch. Validation and test are small enough to be
    evaluated in one piece, so they need no loader.

    Args:
        splits: DatasetSplits from load_dataset.
        batch_size: Number of rows per mini-batch, e.g. 16.
        seed: Seed of the shuffling, so the batch order is the same on every run.

    Returns:
        DataLoader that delivers pairs (X, y) with shapes (b, n_feature) or (b, n_feature, n_length), and (b,).
    """
    # own random generator for the shuffling, independent of the global one
    generator = torch.Generator().manual_seed(seed)
    # features and labels of the training split as one dataset
    dataset = TensorDataset(splits.X_train, splits.y_train)
    # shuffled mini-batches
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)


def class_counts(y, n_class):
    """
    Args:
        y: Class indices, shape (n,).
        n_class: Number of classes.

    Returns:
        List with the number of rows of every class, e.g. [37, 33].
    """
    # count every class index, also classes that do not occur
    return torch.bincount(y, minlength=n_class).tolist()
