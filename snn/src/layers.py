import torch
import torch.nn as nn
from constants import N_MISMATCH
from model import SurrogateLSTM

# allowed range of the conductances in relative units, values from FlexSpike; only ratios matter, every column is a voltage divider
G_MIN = 0.01
G_MAX = 10.0


def load_surrogate(checkpoint_path, device="cpu"):
    """
    Loads a trained surrogate (checkpoint from surrogate_training.ipynb) and freezes it: its weights stay fixed, but gradients
    still flow through it to the crossbars.

    The LSTM dropout is set to 0 instead of switching the surrogate to eval mode. On the GPU (cuDNN) the backward pass through an
    LSTM only works in training mode, and with dropout 0 training and eval mode compute the same.

    Args:
        checkpoint_path: Path to the .pt file, e.g. surrogate/checkpoints/surrogate_lstm_mse_261203_v1.pt.
        device: Device for the surrogate.

    Returns:
        Frozen SurrogateLSTM.
    """
    # weights, size and epoch of the saved model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # rebuild the model with the saved size
    surrogate = SurrogateLSTM(**checkpoint["config"])
    # load the trained weights
    surrogate.load_state_dict(checkpoint["model"])
    # no dropout, also in training mode (see above)
    surrogate.lstm.dropout = 0.0
    # freeze all weights
    surrogate.requires_grad_(False)
    # move to the device
    return surrogate.to(device)


class Crossbar(nn.Module):
    def __init__(self, n_in, n_out):
        """
        Resistor crossbar in front of one layer of neurons, built as in FlexSpike. Every column j is a voltage divider: its output
        voltage z_j = Σ_i g_ij · v_i / Σ_i g_ij is a weighted mean of the row voltages v_i. The rows are the n_in inputs, one bias
        row at VDD and one ground row at 0 V. A learnable value θ_ij gives the conductance g_ij = |θ_ij|; a negative θ_ij means
        that input i reaches column j through an inverter, v_i → VDD - v_i.

        Assumptions for now: ideal inverters, ideal voltage sources (no output resistance R0, checklist 38) and no variation of
        the resistors.

        Args:
            n_in: Number of inputs (features of the data or neurons of the previous layer).
            n_out: Number of columns, one per neuron of this layer.
        """
        super().__init__()
        # small random positive start values as in FlexSpike, rows: n_in inputs, bias, ground
        theta = torch.rand(n_in + 2, n_out) / 10 + G_MIN
        # the bias row starts close to G_MAX, so every column starts near VDD and all neurons fire (a silent neuron passes almost no gradient)
        theta[-2] = G_MAX - theta[-2]
        # learnable conductances θ, shape (n_in + 2, n_out)
        self.theta = nn.Parameter(theta)

    def clip_(self):
        """
        Moves θ back into ±G_MAX. Call after every optimizer step (SNN.clip_ does it for all crossbars). Not done inside forward,
        because changing θ in place there breaks the backward pass when forward runs several times before backward.
        """
        # change the stored values directly, outside of the gradient
        with torch.no_grad():
            self.theta.clamp_(-G_MAX, G_MAX)

    def conductances(self):
        """
        Conductances g = |θ|, at most G_MAX. Values below G_MIN are left out (pruned, g = 0). The pruning uses a
        straight-through gradient, so a pruned value can grow back.

        Returns:
            Tensor of shape (n_in + 2, n_out).
        """
        # conductance of every resistor, capped at G_MAX in case clip_ was not called
        g = self.theta.abs().clamp(max=G_MAX)
        # forward: 0 for values below G_MIN; backward: gradient as without pruning
        return g + (g * (g >= G_MIN) - g).detach()

    def forward(self, x, vdd):
        """
        Args:
            x: Input voltages in V, shape (b, n_in, t).
            vdd: Supply voltage of every row of the batch in V, shape (b,). Sets the bias row and the inverter outputs.

        Returns:
            Column voltages z in V, the inputs of the neurons, shape (b, n_out, t).
        """
        # supply voltage, broadcastable against (b, rows, t)
        vdd = vdd[:, None, None]
        # bias row at VDD for every row of the batch and every time step
        bias = vdd.expand(-1, 1, x.shape[2])
        # ground row at 0 V
        ground = torch.zeros_like(bias)
        # row voltages without inverter, shape (b, n_in + 2, t)
        direct = torch.cat([x, bias, ground], dim=1)
        # row voltages behind an inverter: VDD - v for inputs and bias (bias → 0 V); ground has no inverter and stays at 0 V
        inverted = torch.cat([vdd - x, vdd - bias, ground], dim=1)
        # conductances within the allowed range
        g = self.conductances()
        # share of every resistor in its column, g / Σ g (guarded against a fully pruned column)
        weight = g / g.sum(dim=0, keepdim=True).clamp_min(1e-12)
        # 1 where the input reaches the column directly, 0 where it goes through the inverter
        positive = (self.theta >= 0).float()
        # weighted mean per column: direct rows for positive θ, inverted rows for negative θ
        return torch.einsum("bit,io->bot", direct, weight * positive) + torch.einsum("bit,io->bot", inverted, weight * (1 - positive))


class NeuronLayer(nn.Module):
    def __init__(self, surrogate):
        """
        The neurons of a layer, all computed by the frozen surrogate in one call. Every neuron is the same circuit; neurons only
        differ in their input voltage and their mismatch parameters. One NeuronLayer can therefore serve every layer of the network.

        The input must be on the time grid the surrogate was trained on (currently 5 µs per step, 1000 steps = 5 ms).

        Args:
            surrogate: Frozen SurrogateLSTM from load_surrogate.
        """
        super().__init__()
        # the surrogate of the neuron circuit
        self.surrogate = surrogate

    def forward(self, z, process, mismatch, vdd, temperature):
        """
        Args:
            z: Input voltage of every neuron in V (column voltages of the crossbar), shape (b, n, t).
            process: Process parameters of every row of the batch, shape (b, 9).
            mismatch: Mismatch parameters of every neuron, shape (b, n, 21).
            vdd: VDD of every row in V, shape (b,).
            temperature: Temperature of every row in °C, shape (b,).

        Returns:
            Output voltage of every neuron in V, shape (b, n, t).
        """
        # rows, neurons and time steps
        b, n, t = z.shape
        # one curve per neuron: (b, n, t) → (b·n, t), the neurons of a row stay next to each other
        input_voltage = z.reshape(b * n, t)
        # every neuron gets the process parameters, VDD and temperature of its row
        process = process.repeat_interleave(n, dim=0)
        vdd = vdd.repeat_interleave(n)
        temperature = temperature.repeat_interleave(n)
        # every neuron gets its own mismatch parameters, in the same order as the curves
        mismatch = mismatch.reshape(b * n, N_MISMATCH)
        # output voltage of all neurons in one surrogate call, back to (b, n, t)
        return self.surrogate(input_voltage, process, mismatch, vdd, temperature).reshape(b, n, t)
