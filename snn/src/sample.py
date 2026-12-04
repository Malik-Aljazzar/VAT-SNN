from dataclasses import dataclass

import torch
from constants import N_MISMATCH, N_PROCESS, T_MAX, T_MIN, VDD_MAX, VDD_MIN

# nominal operating point: VDD of the design and room temperature, both inside the range of the surrogate dataset
VDD_NOMINAL = 1.5  # V
T_NOMINAL = 25.0  # °C


@dataclass
class Sample:
    """
    Monte Carlo samples of the manufactured network. One sample is one instance of the whole network with its own variation:
    the process parameters, VDD and temperature are shared by all neurons of the sample, the mismatch parameters are drawn for
    every neuron. Several samples lie side by side along the first axis, s = number of samples.
    """

    # process parameters θ_process (N(0, 1)), shared by all neurons of a sample, shape (s, 9)
    process: torch.Tensor
    # mismatch parameters θ_mismatch (N(0, 1)), one tensor per layer with one row per neuron, shapes (s, n_neurons, 21)
    mismatch: list[torch.Tensor]
    # supply voltage in V, shape (s,)
    vdd: torch.Tensor
    # temperature in °C, shape (s,)
    temperature: torch.Tensor

    def __post_init__(self):
        """
        Checks that all fields have the expected shapes.

        Raises:
            AssertionError: If a field does not have the expected shape.
        """
        # number of samples, taken from the process parameters
        s = self.process.shape[0]
        # one row of process parameters per sample
        assert self.process.shape == (s, N_PROCESS)
        # per layer: one row of mismatch parameters per sample and neuron
        assert all(m.ndim == 3 and m.shape[0] == s and m.shape[2] == N_MISMATCH for m in self.mismatch)
        # one VDD and one temperature per sample
        assert self.vdd.shape == (s,)
        assert self.temperature.shape == (s,)

    @property
    def n_samples(self):
        """
        Returns:
            Number of Monte Carlo samples s.
        """
        return self.process.shape[0]

    def to(self, device):
        """
        Args:
            device: Target device, e.g. torch.device("cuda").

        Returns:
            The same samples with all tensors on the device.
        """
        # move every tensor, the mismatch parameters layer by layer
        return Sample(process=self.process.to(device), mismatch=[m.to(device) for m in self.mismatch],
                      vdd=self.vdd.to(device), temperature=self.temperature.to(device))

    @classmethod
    def nominal(cls, neurons_per_layer):
        """
        One sample without variation: all θ = 0, VDD = 1.5 V, T = 25 °C. Used for nominal training and testing.

        Args:
            neurons_per_layer: Number of neurons in every layer, e.g. SNN.neurons_per_layer → [3, 3].

        Returns:
            Sample with s = 1.
        """
        # all variation parameters at 0, VDD and temperature at their nominal values
        return cls(process=torch.zeros(1, N_PROCESS),
                   mismatch=[torch.zeros(1, n, N_MISMATCH) for n in neurons_per_layer],
                   vdd=torch.full((1,), VDD_NOMINAL),
                   temperature=torch.full((1,), T_NOMINAL))

    @classmethod
    def draw(cls, n_samples, neurons_per_layer, generator=None, process=True, mismatch=True, voltage_temperature=True):
        """
        Draws random samples with the distributions of the surrogate dataset: θ from N(0, 1), VDD and temperature uniform over
        the operating range. Every source of variation can be switched off; it then stays at its nominal value. All values are
        drawn in any case, so with the same generator seed the switched-on sources get the same values as in a full draw.

        Args:
            n_samples: Number of samples s.
            neurons_per_layer: Number of neurons in every layer, e.g. SNN.neurons_per_layer → [3, 3].
            generator: torch.Generator for reproducible samples, e.g. a fixed test set. None → global random state.
            process: Draw the process parameters (otherwise 0).
            mismatch: Draw the mismatch parameters (otherwise 0).
            voltage_temperature: Draw VDD and temperature (otherwise 1.5 V and 25 °C).

        Returns:
            Sample with s = n_samples.
        """
        # process parameters from N(0, 1), set to 0 when switched off
        process_parameters = torch.randn(n_samples, N_PROCESS, generator=generator) * float(process)
        # mismatch parameters from N(0, 1) for every neuron of every layer, set to 0 when switched off
        mismatch_parameters = [torch.randn(n_samples, n, N_MISMATCH, generator=generator) * float(mismatch)
                               for n in neurons_per_layer]
        # VDD and temperature uniform over the operating range of the dataset
        vdd = VDD_MIN + (VDD_MAX - VDD_MIN) * torch.rand(n_samples, generator=generator)
        temperature = T_MIN + (T_MAX - T_MIN) * torch.rand(n_samples, generator=generator)
        # back to the nominal operating point when switched off
        if not voltage_temperature:
            vdd = torch.full_like(vdd, VDD_NOMINAL)
            temperature = torch.full_like(temperature, T_NOMINAL)
        # bundle everything
        return cls(process=process_parameters, mismatch=mismatch_parameters, vdd=vdd, temperature=temperature)
