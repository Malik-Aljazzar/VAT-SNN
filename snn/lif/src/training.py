"""
Training loop and evaluation of a LIFNetwork on one dataset (tabular or time series).
"""

import copy

import torch
import torch.nn.functional as F
from metrics import classification_metrics
from network import LIFNetwork


def train_epoch(network, loader, optimizer, device):
    """
    One pass over the training loader; the weights change after every mini-batch.

    Args:
        network: LIFNetwork to train.
        loader: Training DataLoader with pairs (X, y).
        optimizer: Optimizer over the network parameters.
        device: Device of the network.
    """
    # training mode (the network has no dropout, but keeps the convention)
    network.train()
    # one mini-batch at a time
    for X, y in loader:
        # move features and labels to the device
        X, y = X.to(device), y.to(device)
        # spike counts of the output neurons, shape (b, n_class)
        scores = LIFNetwork.readout(network(X)[-1])
        # cross entropy on the spike counts: pushes the right output neuron to spike more than the others
        loss = F.cross_entropy(scores, y)
        # delete the gradients of the previous step
        optimizer.zero_grad()
        # compute the gradients through all time steps (spike gradient at every spike)
        loss.backward()
        # move the weights one step against the gradient
        optimizer.step()


@torch.no_grad()
def evaluate(network, X, y, n_class, device):
    """
    Runs one whole split through the network (the splits are small enough for one piece) and measures it.

    Args:
        network: LIFNetwork.
        X: Features, shape (n, n_feature) or (n, n_feature, n_length).
        y: Class indices, shape (n,).
        n_class: Number of classes.
        device: Device of the network.

    Returns:
        Dict with "loss" (cross entropy) and all entries of classification_metrics.
    """
    # eval mode, no gradients (decorator)
    network.eval()
    # move the split to the device
    X, y = X.to(device), y.to(device)
    # spike counts of the output neurons
    scores = LIFNetwork.readout(network(X)[-1])
    # predicted classes, ties → UNDECIDED
    prediction = LIFNetwork.predict(scores)
    # metrics of the predictions, moved to the CPU for the plain-number results
    metrics = classification_metrics(y.cpu(), prediction.cpu(), n_class)
    # the loss the training minimises, for the learning curves
    metrics["loss"] = F.cross_entropy(scores, y).item()
    # all values of this split
    return metrics


def fit(network, loader, splits, optimizer, n_epochs, device, print_every=25):
    """
    Trains for n_epochs and keeps the weights of the best epoch. "Best" is the highest balanced accuracy on the validation
    split, ties broken by the lower validation loss. The balanced accuracy is used instead of the accuracy so that on the
    unbalanced datasets a network that only answers the largest class is not chosen.

    Args:
        network: Fresh LIFNetwork on the device.
        loader: Training DataLoader from build_train_loader.
        splits: DatasetSplits of the dataset (for the training and validation metrics).
        optimizer: Optimizer over the network parameters.
        n_epochs: Number of passes over the training split.
        device: Device of the network.
        print_every: Print one line every print_every epochs (0 = silent).

    Returns:
        Dict with "history" (per epoch: loss, accuracy and balanced accuracy of training and validation), "best_epoch"
        (counted from 1), "best_validation" (validation metrics of that epoch) and "best_state" (its weights). The network
        itself is left with the weights of the best epoch.
    """
    # learning curves, one value per epoch
    history = {f"{split}_{key}": [] for split in ("train", "validation")
               for key in ("loss", "accuracy", "balanced_accuracy")}
    # best epoch so far: its key (balanced accuracy, -loss), number, metrics and weights
    best_key, best_epoch, best_validation, best_state = None, 0, None, None
    # one epoch after the other
    for epoch in range(1, n_epochs + 1):
        # one pass over the shuffled training split
        train_epoch(network, loader, optimizer, device)
        # metrics on the full training and validation split with the new weights
        train = evaluate(network, splits.X_train, splits.y_train, splits.n_class, device)
        validation = evaluate(network, splits.X_valid, splits.y_valid, splits.n_class, device)
        # append the values of both splits to the learning curves
        for split, metrics in (("train", train), ("validation", validation)):
            # loss, accuracy and balanced accuracy of the split
            for key in ("loss", "accuracy", "balanced_accuracy"):
                # one value per epoch
                history[f"{split}_{key}"].append(metrics[key])
        # higher balanced accuracy wins, on a tie the lower loss
        key = (validation["balanced_accuracy"], -validation["loss"])
        # remember this epoch if it is the best so far
        if best_key is None or key > best_key:
            # new best values
            best_key, best_epoch, best_validation = key, epoch, validation
            # independent copy of the weights (state_dict alone would change with the next step)
            best_state = copy.deepcopy(network.state_dict())
        # a short progress line now and then
        if print_every and (epoch % print_every == 0 or epoch == 1):
            # loss and balanced accuracy of both splits, plus the best epoch so far
            print(f"epoch {epoch:4d} | train loss {train['loss']:.3f} bal.acc {train['balanced_accuracy']:.3f} | "
                  f"valid loss {validation['loss']:.3f} bal.acc {validation['balanced_accuracy']:.3f} | "
                  f"best epoch {best_epoch}")
    # put the weights of the best epoch back into the network
    network.load_state_dict(best_state)
    # everything the notebook needs for plots and the checkpoint
    return {"history": history, "best_epoch": best_epoch, "best_validation": best_validation, "best_state": best_state}
