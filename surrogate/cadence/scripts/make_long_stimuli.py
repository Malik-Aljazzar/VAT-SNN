"""Long input signals Vg1(t) (10 ms, 50 ms, 250 ms) of all four types A–D for the surrogate length test, as PWL files plus job files for gen_job.sh.

Usage:
  python make_long_stimuli.py base <Name> <group> <firstrun> <numruns> <VDD> <T> <mc seed>
    → stimuli/<Name>/g<group>/{A,B,C}_<len>ms.pwl, groups.csv, jobs_long.txt   (stage 1, 9 jobs; simulate, then fetch)
  python make_long_stimuli.py cascade <Name>
    → stimuli/<Name>/g<group>/D_<len>ms.pwl, jobs_cascade.txt                   (stage 2, 3 jobs; inputs are the vout traces of stage 1)
All other settings (switch-on, edges, 1 µs grid, range 0–1.65 V) as in make_stimuli.py.
The chip group (VDD, T, firstrun, numruns, seed) is copied from the dataset so that the chips have the same process and mismatch values.
"""
# sys: command-line arguments; csv: groups file and result traces
import sys, csv
# Path: file and folder paths
from pathlib import Path
# numpy: arrays and maths
import numpy as np
# the writer and the switch-on constants of the 5 ms signals
from make_stimuli import write, T_ON, RISE, ramp

ROOT = Path(__file__).resolve().parents[1]
# Fixed seed for all random draws, so that the signals are the same on every run
SEED = 7
# Length in ms and the matching Spectre stop time
LENGTHS = {10: "10m", 50: "50m", 250: "250m"}
# Highest allowed input voltage in V
V_MAX = 1.65

def grid_of(t_end):
    """1 µs grid 0 … t_end (the "+ 0.5e-6" makes sure that t_end itself is included)."""
    return np.arange(0, t_end + 0.5e-6, 1e-6)

def level(rng):
    """Step level as in the dataset: half in the dense range 0.75–1.15 V around the thresholds, half over the whole range."""
    return rng.uniform(0.75, 1.15) if rng.random() < 0.5 else rng.uniform(0, V_MAX)

def constant(t_end):
    """Type A: 0 V until T_ON, then a step to 0.95 V that is held to the end."""
    return np.array([0, T_ON, T_ON + RISE, t_end]), np.array([0, 0, 0.95, 0.95])

def steps(t_end, rng):
    """Type B: steps with hold times of 1–2 ms (inside the range of the dataset) until t_end, so the number of steps grows with the length."""
    t, v, now = [0, T_ON], [0, 0], T_ON
    while now + RISE < t_end:
        lvl, hold = level(rng), rng.uniform(1e-3, 2e-3)
        t += [now + RISE]; v += [lvl]
        now = min(now + hold, t_end)
        t += [now]; v += [lvl]
    if t[-1] < t_end:
        t += [t_end]; v += [v[-1]]
    return np.array(t), np.array(v)

def sines(t_end):
    """Type C: offset 0.95 V plus a slow (100 Hz) and a faster (1300 Hz) sine, switch-on ramp over 100 µs, on the 1 µs grid."""
    grid = grid_of(t_end)
    v = 0.95 + 0.25 * np.sin(2 * np.pi * 100 * grid) + 0.08 * np.sin(2 * np.pi * 1300 * grid + 1.0)
    return grid, v * ramp(grid)

def load_pool(folder, length_ms, grid, vdd, rng, size=30):
    """Random vout traces (at least 2 spikes) of the A, B and C signals of this length, interpolated on the grid.

    Args:
        folder (Path): result folder of the group, e.g. exports/<Name>/sims/g29
        length_ms (int): signal length, selects the files <type>_<length>ms_i<chip>.csv
        grid (array): target time grid in s
        vdd (float): supply voltage in V; a spike = rising crossing of vdd/2
        rng (np.random.Generator): picks which traces are read (reading all 150 traces of 250 ms would take long)
        size (int): number of traces to read
    Returns:
        list of arrays (voltages on the grid)
    """
    files = [p for typ in "ABC" for p in sorted(folder.glob(f"{typ}_{length_ms}ms_i*.csv"))]
    pool = []
    for i in rng.permutation(len(files)):
        a = np.loadtxt(files[i], delimiter=",", skiprows=1)
        v = np.interp(grid, a[:, 0], a[:, 2])
        if np.sum((v[:-1] < vdd / 2) & (v[1:] >= vdd / 2)) >= 2:
            pool.append(v)
        if len(pool) == size:
            break
    return pool

def cascade(pool, grid, vdd, rng, k_range=(2, 8), p_inv=0.3, lo=0.75, hi=1.15, min_frac=0.2, tries=200):
    """Type D as in make_stimuli.typ_d, but on the grid of this length: Vg1 = w_b·VDD + Σ w_j·x_j + Σ w_k·(VDD − x_k), weights ≥ 0 summing to 1.

    x = vout traces of the pool, randomly delayed by 0–1 ms; kept if at least min_frac of the time lies in [lo, hi].
    Returns the signal on the grid. Raises RuntimeError if no attempt reaches min_frac.
    """
    for _ in range(tries):
        k = rng.integers(k_range[0], k_range[1] + 1)
        idx = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
        k = len(idx)
        inv = rng.random(k) < p_inv
        shift = rng.uniform(0, 1e-3, k)
        w = rng.dirichlet(np.ones(k + 2))                       # k inputs, bias, ground
        v = w[k] * vdd * np.ones_like(grid)
        for j in range(k):
            x = np.interp(grid - shift[j], grid, pool[idx[j]], left=pool[idx[j]][0])
            v += w[j] * (vdd - x if inv[j] else x)
        v *= ramp(grid)
        if np.mean((v[grid > 0.2e-3] >= lo) & (v[grid > 0.2e-3] <= hi)) >= min_frac:
            return v
    raise RuntimeError("no suitable cascade signal found")

def read_group(S):
    """The single row of groups.csv as a dict."""
    return next(csv.DictReader(open(S / "groups.csv")))

if __name__ == "__main__":
    cmd, name = sys.argv[1], sys.argv[2]
    S = ROOT / "stimuli" / name
    if cmd == "base":
        group, first, runs, vdd, temp, seed = sys.argv[3:9]
        (S / f"g{group}").mkdir(parents=True, exist_ok=True)
        jobs = []
        for length_ms, tstop in LENGTHS.items():
            t_end = length_ms * 1e-3
            rng = np.random.default_rng(SEED + length_ms)
            for typ, (t, v) in {"A": constant(t_end), "B": steps(t_end, rng), "C": sines(t_end)}.items():
                stem = f"{typ}_{length_ms}ms"
                write(S / f"g{group}" / f"{stem}.pwl", t, v)
                jobs.append(f"{group} {first} {runs} {vdd} {temp} {seed} g{group}/{stem}.pwl {tstop}")
        with open(S / "groups.csv", "w", newline="") as fo:
            w = csv.writer(fo); w.writerow(["group", "firstrun", "numruns", "vdd", "temp", "mc_seed"]); w.writerow([group, first, runs, vdd, temp, seed])
        with open(S / "jobs_long.txt", "w", newline="\n") as fo:
            fo.write("\n".join(jobs) + "\n")
        print(f"{name}: {len(jobs)} jobs → {S / 'jobs_long.txt'}")
    elif cmd == "cascade":
        gr = read_group(S)
        jobs = []
        for length_ms, tstop in LENGTHS.items():
            grid = grid_of(length_ms * 1e-3)
            rng = np.random.default_rng(SEED + 1000 + length_ms)
            pool = load_pool(ROOT / "exports" / name / "sims" / f"g{gr['group']}", length_ms, grid, float(gr["vdd"]), rng)
            v = cascade(pool, grid, float(gr["vdd"]), rng)
            stem = f"D_{length_ms}ms"
            write(S / f"g{gr['group']}" / f"{stem}.pwl", grid, v)
            jobs.append(f"{gr['group']} {gr['firstrun']} {gr['numruns']} {gr['vdd']} {gr['temp']} {gr['mc_seed']} g{gr['group']}/{stem}.pwl {tstop}")
            print(f"{stem}: pool of {len(pool)} traces")
        with open(S / "jobs_cascade.txt", "w", newline="\n") as fo:
            fo.write("\n".join(jobs) + "\n")
        print(f"{name}: {len(jobs)} jobs → {S / 'jobs_cascade.txt'}")
