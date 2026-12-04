import functools
from enum import Enum

import torch
import torch.nn.functional as F

# stands in for minus infinity outside the DTW band; finite, so that the gradients never contain inf - inf = nan
NEGATIVE_INFINITY = -1e10


class LossType(Enum):
    """Quantity the surrogate training minimises, chosen in the settings of the training notebook."""

    # plain mean squared error of the unsmoothed curves
    MSE = "mse"
    # van Rossum distance plus a small share of plain MSE (see van_rossum_loss)
    VAN_ROSSUM = "van_rossum"
    # soft dynamic time warping plus a small share of plain MSE (see dtw_loss)
    DTW = "dtw"


def exponential_kernel(tau_steps, length_factor=5):
    """
    Causal exponential kernel exp(-k / tau) for k = 0 … length_factor · tau, normalised to sum 1. Because of the normalisation
    a filtered curve stays in volts.

    Args:
        tau_steps: Time constant of the kernel in time steps.
        length_factor: Length of the kernel in multiples of tau. After 5 · tau the exponential has fallen below 1 %.

    Returns:
        Tensor of shape (length_factor · tau + 1,).
    """
    # time steps k = 0, 1, 2, … covered by the kernel
    k = torch.arange(int(length_factor * tau_steps) + 1, dtype=torch.float32)
    # exponential decay with time constant tau
    kernel = torch.exp(-k / tau_steps)
    # normalise to sum 1
    return kernel / kernel.sum()


def smooth(curves, kernel):
    """
    Filters every curve causally with the kernel: the value at step t is a weighted mean of the steps t, t-1, t-2, …

    Args:
        curves: Voltage curves, shape (b, t).
        kernel: Kernel from exponential_kernel, already on the device of the curves.

    Returns:
        Filtered curves, shape (b, t).
    """
    # conv1d computes a cross-correlation, so the kernel is flipped to look into the past
    weight = kernel.flip(0)[None, None, :]
    # number of steps the kernel reaches back
    pad = weight.shape[-1] - 1
    # repeat the first value on the left, so the start of the curve has a full past and the length stays t
    padded = F.pad(curves[:, None, :], (pad, 0), mode="replicate")
    # filter and drop the channel axis again
    return F.conv1d(padded, weight)[:, 0, :]


def van_rossum_loss(prediction, target, tau_steps=3, mse_weight=0.1):
    """
    van Rossum distance between predicted and SPICE curves plus a small share of plain MSE. Both curves are smoothed with a
    causal exponential kernel before they are compared. A spike that is only slightly shifted then still overlaps with the
    true one and costs little, a missing or extra spike costs a full smoothed spike. The plain MSE keeps the spikes sharp and high.

    Args:
        prediction: Predicted output voltage in V, shape (b, t).
        target: SPICE output voltage in V, shape (b, t).
        tau_steps: Time constant of the kernel in time steps. 3 → 30 µs at 10 µs per step.
        mse_weight: Weight of the plain MSE. 0 → pure van Rossum distance.

    Returns:
        Scalar loss in V².
    """
    # kernel on the same device as the curves
    kernel = exponential_kernel(tau_steps).to(prediction.device)
    # mean squared difference of the smoothed curves (van Rossum distance)
    van_rossum = F.mse_loss(smooth(prediction, kernel), smooth(target, kernel))
    # plus the weighted plain MSE of the unsmoothed curves
    return van_rossum + mse_weight * F.mse_loss(prediction, target)

@functools.lru_cache(maxsize=8)
def band_layout(n_steps, band_steps, device):
    """
    Bookkeeping for soft_dtw. Two curves with n_steps points span an n_steps × n_steps matrix with one cell (i, j) per pair of
    time steps. Only the cells with |i - j| <= band_steps are used (the band). soft_dtw walks through the band along the
    anti-diagonals s = i + j, because a cell only depends on cells of the two anti-diagonals before it. The band cells of one
    anti-diagonal lie in consecutive rows i, so every neighbour of a whole anti-diagonal is one plain slice.

    soft_dtw stores every anti-diagonal with one extra slot on both sides (padding): slot k holds row first row - 1 + k.

    Args:
        n_steps: Number of time steps per curve, e.g. 500.
        band_steps: Half width of the band in time steps, at least 1. 5 → 50 µs at 10 µs per step.
        device: Device for the index tensors.

    Returns:
        rows, cols: Row i and column j of every band cell, anti-diagonal after anti-diagonal, LongTensors of shape (n_cells,).
        diagonals: One tuple (offset, length, up, diagonal) per anti-diagonal s = 0 … 2 · n_steps - 2. Its cells are
            rows[offset:offset + length] and cols[offset:offset + length]. For the whole anti-diagonal, the neighbours (i - 1, j)
            start at slot up and the neighbours (i, j - 1) at slot up + 1 of the padded anti-diagonal s - 1, the neighbours
            (i - 1, j - 1) at slot diagonal of the padded anti-diagonal s - 2.
    """
    # a band of width 0 has no cell on every second anti-diagonal
    assert band_steps >= 1, "band_steps must be at least 1"
    # first row of every anti-diagonal, starting with the two virtual anti-diagonals s = -2 and s = -1 before the matrix
    first_rows = [0, 0]
    # row and column of all band cells and one tuple per anti-diagonal
    rows, cols, diagonals = [], [], []
    # number of band cells listed so far
    offset = 0
    # one anti-diagonal s = i + j at a time
    for s in range(2 * n_steps - 1):
        # first row: inside the matrix (i >= 0 and j = s - i <= n_steps - 1) and inside the band (s - 2i <= band_steps)
        first = max(0, s - (n_steps - 1), (s - band_steps + 1) // 2)
        # last row: inside the matrix (i <= n_steps - 1 and j >= 0) and inside the band (2i - s <= band_steps)
        last = min(n_steps - 1, s, (s + band_steps) // 2)
        # number of band cells on this anti-diagonal
        length = last - first + 1
        # rows and columns of these cells
        rows.extend(range(first, last + 1))
        cols.extend(s - i for i in range(first, last + 1))
        # row first - 1 sits in slot (first - 1) - (first row there - 1) of the padded anti-diagonals s - 1 and s - 2
        diagonals.append((offset, length, first - first_rows[-1], first - first_rows[-2]))
        # remember the first row for the next two anti-diagonals
        first_rows.append(first)
        # the next anti-diagonal starts behind these cells
        offset += length
    # index tensors on the device of the curves, the tuples stay plain Python numbers
    return torch.tensor(rows, device=device), torch.tensor(cols, device=device), tuple(diagonals)


def soft_dtw(x, y, gamma, band_steps):
    """
    Soft dynamic time warping (soft-DTW, Cuturi & Blondel 2017) of every curve pair (x[k], y[k]), restricted to a band.

    DTW compares two curves after bending their time axes onto each other. It looks for the cheapest path from cell (0, 0) to
    cell (t - 1, t - 1) of the matrix of costs (x_i - y_j)², moving one step in i, in j or in both. A path cell (i, j) means
    "point i of x belongs to point j of y". The cost R(i, j) of the cheapest path to (i, j) follows from
    R(i, j) = cost(i, j) + min(R(i - 1, j - 1), R(i - 1, j), R(i, j - 1)). Soft-DTW replaces min with the smooth minimum
    -γ · log(Σ exp(-r / γ)), which makes the result differentiable; γ → 0 gives plain DTW. The band |i - j| <= band_steps
    allows to bend the time axis by at most band_steps steps.

    Internally q = -R / γ is stored, then the smooth minimum of R is a logaddexp of q.

    Args:
        x: Curves, shape (b, t).
        y: Curves, shape (b, t).
        gamma: Smoothing γ in V². Cost differences much larger than γ are treated like a hard minimum.
        band_steps: Half width of the band in time steps, at least 1.

    Returns:
        Soft-DTW value of every pair in V² (sum over the path, not a mean), shape (b,).
    """
    # number of curves and time steps
    b, n_steps = x.shape
    # rows and columns of the band cells and the slices per anti-diagonal
    rows, cols, diagonals = band_layout(n_steps, band_steps, x.device)
    # -cost / γ of every band cell, anti-diagonal after anti-diagonal, shape (b, n_cells)
    negative_cost = -(x[:, rows] - y[:, cols]) ** 2 / gamma
    # one view per anti-diagonal; split joins their gradients in one step, while slicing inside the loop would build a
    # zero tensor of the full size for every anti-diagonal in the backward pass (about 4 times slower at t = 1000)
    costs = negative_cost.split([length for _, length, _, _ in diagonals], dim=1)
    # padded anti-diagonal s = -2: only the virtual start cell (-1, -1) before the matrix, where the path starts with R = 0
    before_previous = x.new_zeros(b, 1)
    # padded anti-diagonal s = -1: no cell, only padding
    previous = x.new_full((b, 2), NEGATIVE_INFINITY)
    # one anti-diagonal at a time, all its cells at once
    for cost, (_, length, up, diagonal) in zip(costs, diagonals):
        # smooth minimum of R over the neighbours (i - 1, j - 1), (i - 1, j) and (i, j - 1), as smooth maximum of q
        best = torch.logaddexp(torch.logaddexp(before_previous[:, diagonal:diagonal + length], previous[:, up:up + length]),
                               previous[:, up + 1:up + 1 + length])
        # add the cost of the cell itself
        q = cost + best
        # move on by one anti-diagonal, the new one gets its padding
        before_previous, previous = previous, F.pad(q, (1, 1), value=NEGATIVE_INFINITY)
    # the last anti-diagonal only holds the end cell (t - 1, t - 1); convert q back to R
    return -gamma * q[:, 0]


def dtw_loss(prediction, target, gamma=0.01, band_steps=5, mse_weight=0.1, chunk_size=1024):
    """
    Soft-DTW divergence between predicted and SPICE curves plus a small share of plain MSE. DTW bends the time axis by up to
    band_steps steps before comparing, so a spike that is a few steps early or late but has the right shape costs little.
    A missing or extra spike, or a time shift beyond the band, still costs a full spike. The plain MSE keeps a share of the
    exact timing in the loss.

    Plain soft-DTW is not 0 for two identical curves. The divergence sdtw(x, y) - (sdtw(x, x) + sdtw(y, y)) / 2
    (Blondel et al. 2021) is. It is divided by the number of time steps, so that it is a value per step in V² like the MSE.

    Args:
        prediction: Predicted output voltage in V, shape (b, t).
        target: SPICE output voltage in V, shape (b, t).
        gamma: Smoothing γ of soft-DTW in V². 0.01 V² = (100 mV)².
        band_steps: Largest time shift DTW may bend away in time steps. 5 → 50 µs at 10 µs per step, just below half the
            shortest spike period (≈ 110 µs), so a spike cannot be matched with its neighbour.
        mse_weight: Weight of the plain MSE. 0 → pure soft-DTW divergence.
        chunk_size: Number of curves per pass through the band, keeps the memory small when all curves come at once.

    Returns:
        Scalar loss in V².
    """
    # soft-DTW divergence of every curve, one chunk of curves at a time
    divergences = []
    # first curve of every chunk
    for start in range(0, len(prediction), chunk_size):
        # predicted and SPICE curves of this chunk
        x, y = prediction[start:start + chunk_size], target[start:start + chunk_size]
        # the three pairs (x, y), (x, x) and (y, y) in one pass
        xy, xx, yy = soft_dtw(torch.cat([x, x, y]), torch.cat([y, x, y]), gamma, band_steps).chunk(3)
        # divergence: 0 for identical curves
        divergences.append(xy - (xx + yy) / 2)
    # mean over all curves, divided by the number of time steps → V² per step
    divergence = torch.cat(divergences).mean() / prediction.shape[1]
    # plus the weighted plain MSE
    return divergence + mse_weight * F.mse_loss(prediction, target)


def compute_loss(prediction, target, loss_type, tau_steps=3, mse_weight=0.1, gamma=0.01, band_steps=5):
    """
    Training loss of the kind chosen with loss_type.

    Args:
        prediction: Predicted output voltage in V, shape (b, t).
        target: SPICE output voltage in V, shape (b, t).
        loss_type: LossType.MSE, LossType.VAN_ROSSUM or LossType.DTW.
        tau_steps: Time constant of the van Rossum kernel in time steps, only used for LossType.VAN_ROSSUM.
        mse_weight: Weight of the plain MSE next to the van Rossum distance or the soft-DTW divergence, not used for LossType.MSE.
        gamma: Smoothing γ of soft-DTW in V², only used for LossType.DTW.
        band_steps: Largest time shift soft-DTW may bend away in time steps, only used for LossType.DTW.

    Returns:
        Scalar loss in V².
    """
    # plain MSE of the unsmoothed curves
    if loss_type is LossType.MSE:
        return F.mse_loss(prediction, target)
    # van Rossum distance plus the weighted plain MSE
    if loss_type is LossType.VAN_ROSSUM:
        return van_rossum_loss(prediction, target, tau_steps, mse_weight)
    # soft-DTW divergence plus the weighted plain MSE
    if loss_type is LossType.DTW:
        return dtw_loss(prediction, target, gamma, band_steps, mse_weight)
    # any other value is a mistake in the settings
    raise ValueError(f"unknown loss type: {loss_type}")
