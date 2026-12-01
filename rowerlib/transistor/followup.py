"""Message-rate sweep and proposal analysis. Run from HydrodynamicCiliaryCoupling."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/six_bead_T")
OUT = ROOT / "dec01_analysis"
GATES = [0, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.35, 0.50]
CYCLES = [16, 12, 8, 6, 4]
NAMES = ["chain_28", "chain_12", "chain_29"]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grid(workers):
    from . import messages as msg
    from . import operating_map as assay

    report = ROOT / Path(read(ROOT / "selection.json")["report"]).name
    out = OUT / report.name
    out.mkdir(exist_ok=True)
    exe = Path("src/rowers_events").resolve()
    tables = []
    for name in NAMES:
        base = report / "source" / name / "baseline"
        archive = report / "messages" / name
        (cell,) = [
            c
            for c in read(base / "plan.json")["cells"]
            if np.isclose(np.degrees(c["value"]), -60)
        ]
        template = base / "tasks" / (cell["id"] + "_r000_high_base.json")
        stamp = read(archive / "settings.json")
        checks = dict(
            engine=digest(exe),
            template=digest(template),
            driver=digest(Path(msg.__file__)),
            implementation={
                str(p): digest(p) for p in sorted(Path("rowerlib").rglob("*.py"))
            },
        )
        if any(stamp.get(k) != v for k, v in checks.items()):
            raise ValueError(
                f"{name}: archived simulator, template or driver differs from current files"
            )
        cfg = read(template)["configuration"]
        bits = assay.output_bits(pd.read_csv(archive / "bits.csv"))
        period = cfg["drives"][0]["period"]
        if not np.allclose(bits.bit_rate, 1 / (2 * period * bits.cycles)):
            raise ValueError("Archived carrier period mismatch")
        repeats = sorted(bits.repeat.unique())
        if len(repeats) != 10:
            raise ValueError(f"{name}: expected ten archived repeats")
        old = set(zip(bits.gate.round(8), bits.cycles, bits.repeat))
        cache = out / "trajectories" / name / digest(archive / "settings.json")
        cache.mkdir(parents=True, exist_ok=True)
        # Reuse completed trajectories from the earlier refine command too.
        previous = (
            ROOT
            / "message_operating"
            / report.name
            / "trajectories"
            / name
            / cache.name
        )
        jobs = []
        for g in GATES:
            for k in CYCLES:
                for r in repeats:
                    if (g, k, r) in old:
                        continue
                    label = f"random_r{r:02}_k{k}_gate{g:g}"
                    cached = previous / label
                    folder = (
                        previous
                        if all((cached / f).exists() for f in ("trace.npz", "bits.csv"))
                        else cache
                    )
                    word = msg.random_word(870100 + int(r))
                    jobs.append((("random", int(r), word, [g] * len(word), k), folder))
        frames = [bits]
        print(
            f"{name}: {len(jobs)} trajectories beyond archive, including cache hits",
            flush=True,
        )
        with ThreadPoolExecutor(workers) as pool:
            pending = [
                pool.submit(msg.simulate, job, cfg, folder, exe) for job, folder in jobs
            ]
            for index, task in enumerate(as_completed(pending), 1):
                frames.append(assay.output_bits(task.result()))
                if index % 10 == 0:
                    print(f"{name}: {index}/{len(jobs)}", flush=True)
        data = pd.concat(frames, ignore_index=True)
        data = data[data.gate.isin(GATES) & data.cycles.isin(CYCLES)]
        tab = assay.summarise(data, name)
        if len(tab) != len(GATES) * len(CYCLES) or not tab.words.eq(10).all():
            raise ValueError("Incomplete message grid")
        tab.to_csv(out / f"{name}_cells.csv", index=False)
        tables.append(tab)
    cells = pd.concat(tables)
    cells.to_csv(out / "message_cells.csv", index=False)
    plot_grid(tables, out)
    print(out / "message_grid.png")


def plot_grid(tables, out):
    fig, axes = plt.subplots(
        2, len(tables), squeeze=False, figsize=(14, 7), constrained_layout=True
    )
    for col, tab in enumerate(tables):
        ax, curves = axes[:, col]
        scatter = ax.scatter(
            tab.gate,
            tab.bit_rate,
            c=tab.balanced_ber,
            cmap="viridis_r",
            vmin=0,
            vmax=1,
            s=85,
            edgecolors="k",
            linewidths=0.4,
        )
        ax.set(
            title=tab.geometry.iloc[0],
            ylabel="Bits per simulation time",
            xlabel="Control / input force",
        )
        for rate, block in tab.groupby("bit_rate"):
            block = block.sort_values("gate")
            curves.errorbar(
                block.gate,
                block.balanced_ber,
                yerr=block.repeat_sem,
                marker=".",
                label=f"{rate:.3f}",
            )
        curves.set(
            xlabel="Control / input force",
            ylabel="Balanced bit-error fraction",
            ylim=(-0.04, 1.04),
        )
        curves.axhline(0.5, color="grey", linestyle=":", lw=1)
    axes[1, -1].legend(title="Bit rate", fontsize=8)
    fig.colorbar(scatter, ax=axes[0].tolist(), label="Balanced bit-error fraction")
    fig.savefig(out / "message_grid.png", dpi=180)
    plt.close(fig)


def heat():
    from . import search as campaign

    settings = read(ROOT / "settings.json")
    start = Path("six_bead_campaign/start.json")
    for name, path in [
        ("rowerlib/transistor/search.py", Path(campaign.__file__)),
        ("start.json", start),
    ]:
        if digest(path) != settings["code"][name]:
            raise ValueError(f"Campaign version mismatch: {name}")
    rows = []
    paths = sorted(ROOT.glob("chain_*.sqlite"))
    if len(paths) != settings["chains"]:
        raise ValueError("Missing chain databases")
    for path in paths:
        idx = int(path.stem.split("_")[-1])
        rng = np.random.default_rng(819100 + idx)
        current = read(start)
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            for expected, (i, state, trial) in enumerate(
                db.execute("select i,state,trial from steps order by i"), 1
            ):
                after = json.loads(state)
                log = json.loads(trial)
                candidate, move, valid = campaign.propose(current, rng)
                if expected != i or move != log["move"] or bool(valid) != log["valid"]:
                    raise ValueError(f"Replay mismatch at {path.stem} step {i}")
                saved = candidate if log["accepted"] else current
                if any(saved[f] != after[0][f] for f in campaign.FIELDS):
                    raise ValueError(f"Geometry mismatch at {path.stem} step {i}")
                if valid:
                    row = dict(
                        chain=idx,
                        iteration=i,
                        loss=log["metrics"]["loss"],
                        accepted=log["accepted"],
                    )
                    for b in (2, 3):
                        for field, label in zip(campaign.FIELDS, ("x", "y", "angle")):
                            row[f"{label}{b}"] = candidate[field][b]
                    rows.append(row)
                current = after[0]
                rng.bit_generator.state = after[-1]
    data = pd.DataFrame(rows)
    cutoff = data.loss.quantile(0.10)
    data["top10"] = data.loss <= cutoff
    data["dx23"] = data.x2 - data.x3
    data["dy23"] = data.y2 - data.y3
    data.to_csv(OUT / "scored_proposals.csv", index=False)
    plot_heat(data, OUT)
    if (ROOT / "selection.json").is_file():
        from .report import branch_coordinates, branch_plots, geometry_paths

        finalists = [
            n for n in read(ROOT / "selection.json")["names"] if n != "start_T"
        ]
        if finalists:
            history = pd.read_csv(ROOT / "search_history.csv")
            branch_plots(branch_coordinates(data), finalists, history, OUT)
            geometry_paths(ROOT, finalists, history, OUT)
    print(
        f"{len(data)} scored proposals; {data.top10.sum()} in top group, cutoff {cutoff:.6g}"
    )


def plot_heat(data, out):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for col, (x, y, title, origin) in enumerate(
        [
            ("x2", "y2", "Bead 2: control", (0, -24)),
            ("x3", "y3", "Bead 3: relay", (0, -12)),
            ("dx23", "dy23", "Bead 2 relative to bead 3", (0, -12)),
        ]
    ):
        edges = [
            np.linspace(data[f].min() - 0.001, data[f].max() + 0.001, 22)
            for f in (x, y)
        ]
        hits = data[data.top10]
        all_bins = np.histogram2d(data[x], data[y], bins=edges)[0]
        top_bins = np.histogram2d(hits[x], hits[y], bins=edges)[0]
        share = np.divide(
            top_bins, all_bins, out=np.full_like(all_bins, np.nan), where=all_bins >= 10
        )
        for ax, values, label in zip(
            axes[:, col],
            (top_bins, share),
            ("Top-decile proposal count", "Top-decile fraction (global ~0.10)"),
        ):
            mesh = ax.pcolormesh(
                *edges, values.T, shading="auto", cmap="viridis", vmin=0
            )
            ax.plot(*origin, marker="x", color="red", markersize=9)
            ax.set(xlabel=x, ylabel=y, aspect="equal")
            fig.colorbar(mesh, ax=ax, label=label)
        axes[0, col].set_title(title)
    fig.savefig(out / "proposal_heatmaps.png", dpi=180)
    plt.close(fig)


def main():
    global ROOT, OUT, NAMES
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("grid", "heat"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    ROOT = args.root
    OUT = ROOT / "dec01_analysis"
    if args.mode == "grid":
        NAMES = [
            name for name in read(ROOT / "selection.json")["names"] if name != "start_T"
        ]
        if not NAMES:
            parser.error("select at least one finalist first")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (args.mode + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "grid":
            grid(args.workers)
        else:
            heat()
