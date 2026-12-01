"""Plot the six-bead message operating map or sample the susceptibility interval."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import sys

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

NAMES = ("chain_28", "chain_12", "chain_29")


def peak_interval(slopes, name):
    group = slopes[(slopes.geometry == name) & (slopes.metric == "Phase transfer S")]
    if group.empty or not np.isfinite(group.slope).all() or group.slope.max() <= 0:
        raise ValueError(f"{name}: no finite positive phase-transfer peak")
    row = group.sort_values("g_low").loc[lambda d: d.slope == d.slope.max()].iloc[0]
    return row.g_low, row.g_high


def output_bits(frame):
    return frame.loc[(frame.kind == "random") & (frame.bead == 5)].copy()


def refine(report, name, bits, band, out, workers):
    from . import messages as msg

    base = report / "source" / name / "baseline"
    (cell,) = [
        c
        for c in msg.read(base / "plan.json")["cells"]
        if np.isclose(np.degrees(c["value"]), -60)
    ]
    template = base / "tasks" / (cell["id"] + "_r000_high_base.json")
    cfg = msg.read(template)["configuration"]
    exe = Path("src/rowers_events").resolve()
    stamp = msg.read(report / "messages" / name / "settings.json")
    current = dict(
        engine=msg.digest(exe),
        template=msg.digest(template),
        driver=msg.digest(Path(msg.__file__)),
        implementation={
            str(p): msg.digest(p) for p in sorted(Path("rowerlib").rglob("*.py"))
        },
    )
    if any(stamp.get(k) != v for k, v in current.items()):
        raise ValueError(
            f"{name}: simulator, message driver or template differs from the archived experiment"
        )
    period = cfg["drives"][0]["period"]
    if not np.allclose(bits.bit_rate, 1 / (2 * bits.cycles * period)):
        raise ValueError(f"{name}: archived rate disagrees with drive period")
    cycles = sorted(bits.cycles.unique())
    repeats = sorted(bits.repeat.unique())
    lo, hi = band
    gates = sorted(set(round(float(v), 8) for v in [lo, (lo + hi) / 2, hi]))
    existing = set(zip(bits.gate.round(8), bits.cycles, bits.repeat))
    jobs = []
    for g in gates:
        for k in cycles:
            for r in repeats:
                if (g, k, r) not in existing:
                    word = msg.random_word(870100 + int(r))
                    jobs.append(("random", int(r), word, [g] * len(word), int(k)))
    folder = (
        out
        / "trajectories"
        / name
        / msg.digest(report / "messages" / name / "settings.json")
    )
    folder.mkdir(parents=True, exist_ok=True)
    print(
        f"{name}: gates {gates}, {len(jobs)} message trajectories before cache reuse",
        flush=True,
    )
    frames = [bits]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(msg.simulate, j, cfg, folder, exe) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            frames.append(output_bits(f.result()))
            if i % 10 == 0 or i == len(jobs):
                print(f"{name}: {i}/{len(jobs)}", flush=True)
    return pd.concat(frames, ignore_index=True)


def summarise(bits, name):
    keys = ["gate", "bit_rate", "repeat"]
    if bits.duplicated(keys + ["index"]).any() or not bits.sent.isin([0, 1]).all():
        raise ValueError(f"{name}: duplicate symbols or invalid sent bits")
    counts = bits.groupby(keys + ["sent"]).size().unstack(fill_value=0)
    if list(counts.columns) != [0, 1] or not (counts == 16).all().all():
        raise ValueError(f"{name}: expected 16 zeros and 16 ones per word")
    errors = (
        bits.assign(error=bits.decoded.ne(bits.sent))
        .groupby(keys + ["sent"])
        .error.mean()
        .unstack()
    )
    errors.columns = ["ber0", "ber1"]
    errors["balanced_ber"] = errors.mean(axis=1)
    summary = (
        errors.groupby(level=["gate", "bit_rate"])
        .agg(
            balanced_ber=("balanced_ber", "mean"),
            repeat_sem=("balanced_ber", "sem"),
            words=("balanced_ber", "size"),
            ber0=("ber0", "mean"),
            ber1=("ber1", "mean"),
        )
        .reset_index()
    )
    if (summary.words != bits.repeat.nunique()).any():
        raise ValueError(f"{name}: missing repeats in a measured cell")
    return summary.assign(geometry=name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["archive", "refine"])
    root = Path("results/six_bead_T")
    p.add_argument("--report", type=Path)
    p.add_argument("--slopes", type=Path, default=root / "gate_sweep/slopes.csv")
    p.add_argument("--out", type=Path, default=root / "message_operating")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    report = (
        a.report
        or root / Path(json.loads((root / "selection.json").read_text())["report"]).name
    )
    slopes = pd.read_csv(a.slopes)
    out = a.out / report.name
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4), sharey=True, sharex=True, constrained_layout=True
    )
    tables = []
    for name, ax in zip(NAMES, axes):
        band = peak_interval(slopes, name)
        bits = output_bits(pd.read_csv(report / "messages" / name / "bits.csv"))
        if a.mode == "refine":
            bits = refine(report, name, bits, band, out, a.workers)
        tab = summarise(bits, name).assign(peak_low=band[0], peak_high=band[1])
        tables.append(tab)
        ax.axvspan(*band, facecolor="0.88", edgecolor="0.55", zorder=0)
        sc = ax.scatter(
            tab.gate,
            tab.bit_rate,
            c=tab.balanced_ber,
            vmin=0,
            vmax=1,
            cmap="viridis_r",
            s=68,
            edgecolors="black",
            linewidths=0.5,
        )
        ax.set(title=name, xlabel=r"$F_C/F_I$")
    axes[0].set_ylabel("Bit rate (bits per simulation time)")
    fig.colorbar(sc, ax=axes.tolist(), label="Balanced bit-error fraction")
    fig.suptitle("Bead 5 message fidelity · grey band marks peak step susceptibility")
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / (a.mode + "_cells.csv"), index=False)
    target = out / (a.mode + "_map.png")
    fig.savefig(target, dpi=200)
    print(target.resolve(), flush=True)


if __name__ == "__main__":
    main()
