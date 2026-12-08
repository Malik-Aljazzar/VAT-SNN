import torch.nn as nn
from layers import Crossbar, NeuronLayer


class SNN(nn.Module):
    def __init__(self, topology, surrogate):
        """
        Spiking neural network of analog neurons. Every layer is a crossbar followed by neurons, the neurons are the frozen
        surrogate. Only the crossbar conductances are learned. The variation (Sample) is not part of the model but an input of
        forward, so the same network can be trained and tested nominally or with any number of Monte Carlo samples.

        Args:
            topology: Number of inputs, neurons per hidden layer and outputs, e.g. [4, 3, 3].
            surrogate: Frozen SurrogateLSTM from load_surrogate, shared by all neurons.
        """
        super().__init__()
        # one crossbar per layer, from every layer size to the next
        self.crossbars = nn.ModuleList(Crossbar(n_in, n_out) for n_in, n_out in zip(topology[:-1], topology[1:]))
        # the neurons, the same for all layers
        self.neurons = NeuronLayer(surrogate)
        # number of neurons in every layer, e.g. [3, 3] for topology [4, 3, 3]; needed to create a Sample
        self.neurons_per_layer = list(topology[1:])

    def clip_(self):
        """
        Moves the conductances of all crossbars back into the allowed range ±G_MAX. Call after every optimizer step.
        """
        # all submodules of the network, of which only the crossbars have conductances
        for module in self.modules():
            # isinstance also tells the type checker that module is a Crossbar
            if isinstance(module, Crossbar):
                # every crossbar clips its own θ
                module.clip_()

    def forward(self, x, sample):
        """
        Runs every input on every Monte Carlo sample.

        Args:
            x: Input voltages in V, shape (b, n_in, t), on the time grid of the surrogate.
            sample: Sample with s Monte Carlo samples, on the same device as x.

        Returns:
            Output voltage of every output neuron in V, shape (s, b, n_out, t).
        """
        # number of samples and of inputs
        s, b = sample.n_samples, x.shape[0]
        # every input once per sample: (s·b, n_in, t), rows k·b … (k+1)·b - 1 belong to sample k
        v = x.repeat(s, 1, 1)
        # process parameters, VDD and temperature of the sample of every row
        process = sample.process.repeat_interleave(b, dim=0)
        vdd = sample.vdd.repeat_interleave(b)
        temperature = sample.temperature.repeat_interleave(b)
        # layer after layer: crossbar, then neurons with the mismatch parameters of this layer
        for crossbar, mismatch in zip(self.crossbars, sample.mismatch):
            # column voltages = inputs of the neurons
            z = crossbar(v, vdd)
            # output voltages of the neurons = inputs of the next layer
            v = self.neurons(z, process, mismatch.repeat_interleave(b, dim=0), vdd, temperature)
        # split the rows into samples and inputs again
        return v.reshape(s, b, *v.shape[1:])

    @staticmethod
    def readout(vout):
        """
        Class scores from the output curves: the mean output voltage of every output neuron, which grows with its spike rate.
        The class with the highest score wins.

        Args:
            vout: Output curves, shape (..., n_out, t), e.g. the result of forward.

        Returns:
            Scores, shape (..., n_out).
        """
        # mean over the time axis
        return vout.mean(dim=-1)
