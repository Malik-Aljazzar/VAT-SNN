"""
Spiking network of LIF layers, readout and checkpoints.
"""

from pathlib import Path

import torch
import torch.nn as nn
from lif import LIFLayer

# folder for the trained networks: this file lies in VAT_SNN/snn/lif/src, the checkpoints in VAT_SNN/snn/lif/checkpoints
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"

# label of a row whose highest spike count is shared by several output neurons (no decision, counted as wrong)
UNDECIDED = -1


class LIFNetwork(nn.Module):
    def __init__(self, topology, n_steps, beta, threshold, slope, bias_init):
        """
        Feed-forward network of LIF layers. A static feature vector (tabular dataset, values 0 … 1) is applied as a
        constant input current for n_steps time steps, like a constant input voltage on the IGZO neuron. A time series
        (one value per channel and step) is applied step by step, so then n_steps must equal its length. Every class has
        one output neuron, and the class whose neuron spikes most often wins.

        Args:
            topology: Number of inputs, neurons per hidden layer and outputs, e.g. [6, 7, 3].
            n_steps: Number of simulated time steps per input, e.g. 50 (tabular) or 64 (time series of 64 steps).
            beta: Leak factor of all neurons per time step, e.g. 0.9.
            threshold: Firing threshold of all neurons, e.g. 1.0.
            slope: Steepness of the spike gradient, e.g. 5.0.
            bias_init: Start value of all biases, e.g. 0.3 (see LIFLayer).
        """
        super().__init__()
        # everything needed to rebuild the network, stored in the checkpoint
        self.config = dict(topology=list(topology), n_steps=n_steps, beta=beta, threshold=threshold, slope=slope,
                           bias_init=bias_init)
        # number of time steps per input
        self.n_steps = n_steps
        # one LIF layer from every layer size to the next
        self.layers = nn.ModuleList(LIFLayer(n_in, n_out, beta, threshold, slope, bias_init)
                                    for n_in, n_out in zip(topology[:-1], topology[1:]))

    def encode(self, x):
        """
        Input current of every time step. A feature vector is repeated in every step (constant input, as PSNN does with
        N_time); a time series already has its time axis and is used as it is.

        Args:
            x: Features, shape (b, n_feature) or time series, shape (b, n_feature, n_steps).

        Returns:
            Input of every time step, shape (b, n_feature, n_steps).
        """
        # time series: one value per channel and step, nothing to repeat
        if x.dim() == 3:
            # the network simulates exactly as many steps as the series is long
            assert x.shape[-1] == self.n_steps, f"time series has {x.shape[-1]} steps, network expects {self.n_steps}"
            # use the signal as input current
            return x
        # add a time axis and repeat the vector along it without copying memory
        return x.unsqueeze(-1).expand(-1, -1, self.n_steps)

    def forward(self, x):
        """
        Args:
            x: Features, shape (b, n_feature), or time series, shape (b, n_feature, n_steps).

        Returns:
            List with the spikes of every layer, shapes (b, n_neurons, n_steps); the last entry is the output layer.
        """
        # input current of every time step
        v = self.encode(x)
        # spikes of every layer
        spikes = []
        # layer after layer: the spikes of one layer are the input of the next
        for layer in self.layers:
            # spikes of this layer
            v = layer(v)
            # keep them for the readout and for the analysis of the hidden layers
            spikes.append(v)
        # spikes of all layers
        return spikes

    @staticmethod
    def readout(output_spikes):
        """
        Class scores: the number of spikes of every output neuron.

        Args:
            output_spikes: Spikes of the output layer, shape (b, n_class, n_steps).

        Returns:
            Spike counts, shape (b, n_class), used as logits of the cross entropy.
        """
        # count the spikes over time
        return output_spikes.sum(dim=-1)

    @staticmethod
    def predict(scores):
        """
        Predicted class: the output neuron with the most spikes. If several neurons share the highest count (e.g. all are
        silent), the row is UNDECIDED instead of silently taking the first class.

        Args:
            scores: Spike counts, shape (b, n_class).

        Returns:
            Class index of every row or UNDECIDED, shape (b,).
        """
        # highest count of every row
        best = scores.max(dim=-1, keepdim=True).values
        # number of output neurons that reach it
        n_best = (scores == best).sum(dim=-1)
        # index of the first neuron with the highest count
        prediction = scores.argmax(dim=-1)
        # rows with a tie get no decision
        return torch.where(n_best == 1, prediction, torch.full_like(prediction, UNDECIDED))


def checkpoint_path(name):
    """
    Args:
        name: Dataset name, e.g. "acuteinflammation".

    Returns:
        Path of the checkpoint of this dataset, e.g. snn/lif/checkpoints/acuteinflammation_lif.pt.
    """
    # one checkpoint per dataset, overwritten by the next training run
    return CHECKPOINT_DIR / f"{name}_lif.pt"


def save_checkpoint(path, network, **info):
    """
    Saves the network with everything needed to rebuild it.

    Args:
        path: Target file.
        network: Trained LIFNetwork.
        **info: Additional values to store, e.g. dataset name, epoch, validation metrics and training history.
    """
    # create the folder if it does not exist yet
    path.parent.mkdir(parents=True, exist_ok=True)
    # weights on the CPU, so the checkpoint loads on any device
    state = {key: value.cpu() for key, value in network.state_dict().items()}
    # config, weights and additional values in one file
    torch.save({"config": network.config, "model": state, **info}, path)


def load_checkpoint(path, device="cpu"):
    """
    Rebuilds a saved network.

    Args:
        path: Checkpoint from save_checkpoint.
        device: Device for the network.

    Returns:
        Pair (network in eval mode, full checkpoint dict).
    """
    # read the file; it also holds plain Python values (history), so weights_only must be off
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    # rebuild the network with the saved config
    network = LIFNetwork(**checkpoint["config"])
    # copy the trained weights into it
    network.load_state_dict(checkpoint["model"])
    # move to the device and switch to eval mode
    return network.to(device).eval(), checkpoint
