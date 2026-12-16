"""
Loads the tabular datasets from VAT_SNN/dataset and wraps them into DataLoaders.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

# folder with the .ds files: this file lies in VAT_SNN/snn/lif/src, so three levels up is VAT_SNN
DATASET_DIR = Path(__file__).resolve().parents[3] / "dataset"


@dataclass
class TabularSplits:
    """
    Training, validation and test split of one tabular dataset. Every feature is already min-max scaled to 0 … 1, every
    label is a class index 0 … n_class - 1.
    """

    # dataset name, e.g. "vertebralcolumn3clases"
    name: str
    # number of input features
    n_feature: int
    # number of classes
    n_class: int
    # features of the training split, shape (n_train, n_feature)
    X_train: torch.Tensor
    # class index of every training row, shape (n_train,)
    y_train: torch.Tensor
    # features and labels of the validation split
    X_valid: torch.Tensor
    y_valid: torch.Tensor
    # features and labels of the test split
    X_test: torch.Tensor
    y_test: torch.Tensor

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
    Reads Dataset_<name>.ds. The file is a PyTorch pickle prepared in the PSNN repository with a 60/20/20 split.

    Args:
        name: Dataset name, e.g. "acuteinflammation".

    Returns:
        TabularSplits with float32 features and int64 labels.
    """
    # the file is a pickled dict, not just tensors, so weights_only must be off
    data = torch.load(DATASET_DIR / f"Dataset_{name}.ds", weights_only=False)
    # copy the fields we need, features as float32 and labels as int64 (the type cross entropy expects)
    return TabularSplits(name=name, n_feature=int(data["n_feature"]), n_class=int(data["n_class"]),
                         X_train=data["X_train"].float(), y_train=data["y_train"].long(),
                         X_valid=data["X_valid"].float(), y_valid=data["y_valid"].long(),
                         X_test=data["X_test"].float(), y_test=data["y_test"].long())


def build_train_loader(splits, batch_size, seed):
    """
    DataLoader over the training split that shuffles the rows in every epoch. Validation and test are small enough to be
    evaluated in one piece, so they need no loader.

    Args:
        splits: TabularSplits from load_dataset.
        batch_size: Number of rows per mini-batch, e.g. 16.
        seed: Seed of the shuffling, so the batch order is the same on every run.

    Returns:
        DataLoader that delivers pairs (X, y) with shapes (b, n_feature) and (b,).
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
