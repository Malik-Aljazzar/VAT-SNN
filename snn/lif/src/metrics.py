"""
Classification metrics in plain torch (no scikit-learn in the environment).

UNDECIDED predictions (tie of the output spike counts) count as wrong in every metric.
"""

import torch
from network import UNDECIDED


def confusion_matrix(y_true, y_pred, n_class):
    """
    Args:
        y_true: True class indices, shape (n,).
        y_pred: Predicted class indices or UNDECIDED, shape (n,).
        n_class: Number of classes.

    Returns:
        Counts, shape (n_class, n_class + 1): row = true class, column = predicted class, last column = undecided.
    """
    # undecided rows go to the extra last column
    column = torch.where(y_pred == UNDECIDED, torch.full_like(y_pred, n_class), y_pred)
    # one number per (true, predicted) pair, counted with bincount
    flat = y_true * (n_class + 1) + column
    # count and fold back into a matrix
    return torch.bincount(flat, minlength=n_class * (n_class + 1)).reshape(n_class, n_class + 1)


def classification_metrics(y_true, y_pred, n_class):
    """
    Accuracy, balanced accuracy, per-class recall and precision, macro F1 and the share of undecided rows.

    Recall of a class = share of its rows that were recognised (for two classes: recall of class 1 = sensitivity, recall
    of class 0 = specificity). Balanced accuracy = mean recall over the classes; unlike the accuracy it does not reward a
    network that always predicts the largest class.

    Args:
        y_true: True class indices, shape (n,).
        y_pred: Predicted class indices or UNDECIDED, shape (n,).
        n_class: Number of classes.

    Returns:
        Dict with floats "accuracy", "balanced_accuracy", "macro_f1", "undecided" and lists "recall", "precision".
    """
    # counts of every (true, predicted) pair, last column = undecided
    matrix = confusion_matrix(y_true, y_pred, n_class).float()
    # correctly recognised rows of every class (diagonal)
    correct = matrix[:, :n_class].diagonal()
    # number of rows of every class
    per_class = matrix.sum(dim=1)
    # number of rows predicted as every class (undecided rows are not predicted as any class)
    predicted = matrix[:, :n_class].sum(dim=0)
    # share of recognised rows per class; a class without rows counts as 0
    recall = torch.where(per_class > 0, correct / per_class.clamp_min(1), torch.zeros_like(correct))
    # share of correct rows among those predicted as the class; a class never predicted counts as 0
    precision = torch.where(predicted > 0, correct / predicted.clamp_min(1), torch.zeros_like(correct))
    # harmonic mean of precision and recall per class, 0 where both are 0
    f1 = torch.where(precision + recall > 0, 2 * precision * recall / (precision + recall).clamp_min(1e-12),
                     torch.zeros_like(correct))
    # collect everything as plain Python numbers
    return {"accuracy": (correct.sum() / matrix.sum()).item(),
            "balanced_accuracy": recall.mean().item(),
            "macro_f1": f1.mean().item(),
            "undecided": (matrix[:, n_class].sum() / matrix.sum()).item(),
            "recall": recall.tolist(),
            "precision": precision.tolist()}


def majority_baseline(y_train, y_eval, n_class):
    """
    Accuracy of a "network" that always answers the most frequent class of the training split. A trained network must beat
    it to have learned anything; its balanced accuracy is always 1 / n_class.

    Args:
        y_train: Class indices of the training split, shape (n_train,).
        y_eval: Class indices of the split to evaluate, shape (n,).
        n_class: Number of classes.

    Returns:
        Accuracy of the constant answer on y_eval.
    """
    # most frequent class in training
    majority = torch.bincount(y_train, minlength=n_class).argmax()
    # share of rows of that class in the evaluated split
    return (y_eval == majority).float().mean().item()
