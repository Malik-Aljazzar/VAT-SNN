"""
Leaky integrate-and-fire (LIF) neurons in plain PyTorch.

A spike is a step function of the membrane voltage, whose derivative is zero almost everywhere. For training, the backward
pass replaces it by the derivative of a smooth curve (fast sigmoid). In the literature this is called a "surrogate gradient";
here it is called the spike gradient, because in this project "surrogate" means the LSTM model of the IGZO neuron circuit.
"""

import torch
import torch.nn as nn


class SpikeFunction(torch.autograd.Function):
    """
    Forward: spike = 1 where the membrane voltage is above the threshold, else 0.
    Backward: derivative of the fast sigmoid, 1 / (slope · |u| + 1)², with u = membrane voltage - threshold.
    """

    @staticmethod
    def forward(ctx, u, slope):
        """
        Args:
            ctx: Context to keep values for the backward pass.
            u: Membrane voltage minus threshold, any shape.
            slope: Steepness of the fast sigmoid; larger = narrower gradient around the threshold.

        Returns:
            Spikes (0. or 1.), same shape as u.
        """
        # keep u for the backward pass
        ctx.save_for_backward(u)
        # keep the slope as a plain number
        ctx.slope = slope
        # step function: 1 above the threshold, 0 below
        return (u > 0).to(u.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        """
        Args:
            ctx: Context with u and the slope from the forward pass.
            grad_output: Gradient of the loss with respect to the spikes.

        Returns:
            Gradient with respect to u, and None for the slope (not learned).
        """
        # u from the forward pass
        (u,) = ctx.saved_tensors
        # derivative of the fast sigmoid, largest (= 1) exactly at the threshold
        spike_gradient = 1.0 / (ctx.slope * u.abs() + 1.0) ** 2
        # chain rule; the slope gets no gradient
        return grad_output * spike_gradient, None


class LIFLayer(nn.Module):
    def __init__(self, n_in, n_out, beta, threshold, slope, bias_init):
        """
        One layer of LIF neurons behind a fully connected layer. In every time step t:

            I[t] = W · x[t] + b                    (input current)
            U[t] = β · U[t-1] + I[t] - S[t-1] · ϑ  (leak, integrate, reset by subtracting the threshold)
            S[t] = 1 if U[t] > ϑ else 0            (spike)

        Args:
            n_in: Number of inputs (features or neurons of the previous layer).
            n_out: Number of LIF neurons.
            beta: Leak factor β per time step, 0 < β < 1; the membrane loses (1 - β) of its voltage every step.
            threshold: Firing threshold ϑ.
            slope: Steepness of the spike gradient (see SpikeFunction).
            bias_init: Start value of every bias b. A positive value lets every neuron spike at the start of training: a
                constant current I gives the membrane voltage I / (1 - β) in the long run, so with β = 0.9 a neuron spikes
                once I > 0.1 · ϑ. A neuron that never spikes passes almost no gradient and would stay silent.
        """
        super().__init__()
        # learnable weights W and bias b
        self.fc = nn.Linear(n_in, n_out)
        # the same positive start value for every bias, so that no neuron starts silent
        nn.init.constant_(self.fc.bias, bias_init)
        # fixed neuron parameters, the same for all neurons of the layer
        self.beta = beta
        self.threshold = threshold
        self.slope = slope

    def forward(self, x):
        """
        Args:
            x: Input spikes or values of every time step, shape (b, n_in, t).

        Returns:
            Spikes of every neuron, shape (b, n_out, t).
        """
        # input current of every time step at once: (b, n_in, t) → (b, t, n_in) → (b, t, n_out)
        current = self.fc(x.transpose(1, 2))
        # membrane voltage, starts at 0 for every neuron
        membrane = torch.zeros_like(current[:, 0])
        # spikes of the previous step, none at the start
        spike = torch.zeros_like(membrane)
        # spikes of all time steps
        spikes = []
        # step through time
        for t in range(current.shape[1]):
            # leak, integrate the current and subtract the threshold where the neuron spiked in the last step; the reset is
            # detached, so the gradient flows only through the integration (more stable training)
            membrane = self.beta * membrane + current[:, t] - spike.detach() * self.threshold
            # spike where the membrane is above the threshold (smooth gradient in the backward pass)
            spike = SpikeFunction.apply(membrane - self.threshold, self.slope)
            # keep the spikes of this step
            spikes.append(spike)
        # stack along the last axis: (b, n_out, t)
        return torch.stack(spikes, dim=-1)
