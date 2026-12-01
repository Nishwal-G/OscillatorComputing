"""Analyse completed rower runs. Optionally run the installed full driver first."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RATIOS = (0.0, 0.25, 0.5)
STEPS = (-45, 45)
EDGES = np.linspace(-np.pi, np.pi, 37)


def read(path):
    return json.loads(path.read_text())


def series(path, beads):
    with np.load(path) as z:
        return z["time"], z["phase"][:, beads]


def locate(cache, base, cell, rep, theta, fraction, step, fractions):
    path = cache / f"r{rep:03}_theta{theta}_f{fraction:g}_step{step}.npz"
    if path.is_file():
        return path
    if fraction in (0, 1):
        mode = (
            ("high" if fraction else "low")
            + "_"
            + {-45: "negative", 0: "base", 45: "positive"}[step]
        )
    elif step == 0 and fraction in fractions:
        mode = f"transfer_{fractions.index(fraction)}"
    else:
        raise FileNotFoundError(path)
    prefix = f"{cell}_r{rep:03}_{mode}"
    folder = base / "runs" / prefix
    path = folder / "event_phases.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path} and matching cached trajectory")
    stamp = read(folder / "complete.json")
    taskhash = hashlib.sha256(
        (base / "tasks" / (prefix + ".json")).read_bytes()
    ).hexdigest()
    if (
        stamp["task_sha256"] != taskhash
        or stamp["exe_sha256"] != read(cache / "provenance.json")["engine"]
    ):
        raise ValueError(f"Trajectory provenance differs for {prefix}")
    return path


def plot(hist, beads, dest, title):
    centres = (EDGES[1:] + EDGES[:-1]) / 2
    fig, axes = plt.subplots(
        len(RATIOS),
        len(beads),
        subplot_kw={"projection": "polar"},
        figsize=(4.3 * len(beads), 10),
        squeeze=False,
    )
    for row, ratio in enumerate(RATIOS):
        for col, b in enumerate(beads):
            ax = axes[row, col]
            for step, colour in zip(STEPS, ["#236b97", "#c25223"]):
                mass = hist[ratio, b, step]
                ax.plot(
                    np.r_[centres, centres[0]],
                    np.r_[mass, mass[0]],
                    color=colour,
                    label=f"{step:+}° step",
                )
                ax.axvline(np.radians(step), color=colour, ls=":", lw=0.9)
            ax.set_ylim(
                0,
                max(
                    0.07,
                    max(hist[ratio, b, s].max() for b in beads for s in STEPS) * 1.06,
                ),
            )
            ax.set_thetagrids(
                [0, 45, 90, 135, 180, 225, 270, 315],
                ["0°", "+45°", "+90°", "+135°", "180°", "−135°", "−90°", "−45°"],
            )
            ax.tick_params(labelsize=8)
            ax.set_title(f"Control / input = {ratio:g}    ·    Bead {b}", pad=12)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.suptitle(title + "\nProbability per 10° bin · dotted rays mark imposed shifts")
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def run(name, source, output, example):
    base = source / name / "baseline"
    root = output / name
    df = pd.read_csv(root / "full/response_per_repeat.csv")
    theta = -60
    data = df[(df.theta == theta) & df.Fc_over_Fi.isin(RATIOS) & df.step.isin(STEPS)]
    repeats = sorted(data.repeat.unique())
    if example not in repeats:
        raise ValueError(f"Example repeat {example} missing in {name}")
    (cell,) = [
        c
        for c in read(base / "plan.json")["cells"]
        if np.isclose(np.degrees(c["value"]), theta)
    ]
    beads = cell["outputs"]
    criteria = cell["protocol"]
    dest = root / "phase_circles"
    dest.mkdir(parents=True, exist_ok=True)
    individual, pooled, rows = {}, {}, []
    fig, axes = plt.subplots(
        3, len(beads), figsize=(12, 7), squeeze=False, sharex=True, sharey=True
    )
    for i, ratio in enumerate(RATIOS):
        frac = ratio / criteria["control_ratio"]
        for rep in repeats:

            def load(step):
                return series(
                    locate(
                        root / "cache",
                        base,
                        cell["id"],
                        rep,
                        theta,
                        frac,
                        step,
                        criteria["fractions"],
                    ),
                    beads,
                )

            t, ref = load(0)

            def mask(which):
                lo, hi = criteria["phase"][which]
                return (t >= lo) & (t < hi)

            for step in STEPS:
                ts, shift = load(step)
                if not np.array_equal(t, ts):
                    raise ValueError("Paired trajectories have different time grids")
                for j, b in enumerate(beads):
                    d = shift[:, j] - ref[:, j]
                    pre = d[mask("pre")]
                    post = d[mask("post")]
                    if (
                        not pre.size
                        or not post.size
                        or not np.isfinite(pre).all()
                        or not np.isfinite(post).all()
                    ):
                        raise ValueError(
                            f"Incomplete phase coverage for {name}, repeat {rep}, bead {b}"
                        )
                    angle = np.angle(
                        np.exp(1j * (post - np.angle(np.exp(1j * pre).mean())))
                    )
                    z = np.exp(1j * angle).mean()
                    (saved,) = data[
                        (data.Fc_over_Fi == ratio)
                        & (data.step == step)
                        & (data.repeat == rep)
                        & (data.bead == b)
                    ].itertuples()
                    expected = saved.post_coherence * np.exp(
                        1j * np.radians(saved.delta_deg)
                    )
                    if not np.isclose(z, expected, atol=1e-6):
                        raise ValueError(
                            f"Raw phases disagree with saved response: {name}, {ratio}, {step}, {rep}, {b}"
                        )
                    mass = np.histogram(angle, bins=EDGES)[0] / angle.size
                    k = ratio, b, step
                    pooled[k] = pooled.get(k, 0) + mass / len(repeats)
                    rows.extend(
                        (ratio, b, step, rep, lo, hi, v)
                        for lo, hi, v in zip(
                            np.degrees(EDGES[:-1]), np.degrees(EDGES[1:]), mass
                        )
                    )
                    if rep == example:
                        individual[k] = mass
                        ax = axes[i, j]
                        ax.scatter(
                            t[mask("post")],
                            np.degrees(angle),
                            s=0.2,
                            alpha=0.32,
                            rasterized=True,
                            label=f"{step:+}°",
                        )
                        ax.set_title(f"Control / input {ratio:g} · bead {b}")
                        ax.set_yticks([-180, -90, 0, 90, 180])
    axes[0, 0].legend(markerscale=6)
    fig.supxlabel("Simulation time")
    fig.supylabel("Paired phase displacement (degrees)")
    fig.tight_layout()
    fig.savefig(dest / "time_traces.png", dpi=160)
    plt.close(fig)
    plot(individual, beads, dest / "one_repeat.png", f"{name} · repeat {example}")
    plot(
        pooled,
        beads,
        dest / "all_repeats.png",
        f"{name} · {len(repeats)} equally weighted repeats",
    )
    pd.DataFrame(
        rows,
        columns="Fc_over_Fi bead step repeat lower_deg upper_deg probability".split(),
    ).to_csv(dest / "phase_bins.csv", index=False)
    print(dest, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", default=["g017_c00", "g025_c05"])
    ap.add_argument("--source", type=Path)
    ap.add_argument(
        "--out", type=Path, default=Path("results/transistor_characterisation")
    )
    ap.add_argument("--example", type=int, default=0)
    ap.add_argument(
        "--full",
        action="store_true",
        help="Run installed characterise_rowers.py full before plotting",
    )
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    source = args.source
    if source is None:
        runid = "shortlist_validation_20261119_105039_ErsVHy"
        for candidate in (
            Path("results/eventlab_20261110_204511") / runid,
            Path("rower_characterisation") / runid,
        ):
            if all(
                (candidate / n / "baseline/plan.json").is_file() for n in args.names
            ):
                source = candidate
                break
    if source is None:
        ap.error(
            "Supply --source pointing to the extracted shortlist validation folder"
        )
    if args.full:
        subprocess.run(
            [
                sys.executable,
                "rower_characterisation/characterise_rowers.py",
                "full",
                "--source",
                str(source),
                "--out",
                str(args.out),
                "--names",
                *args.names,
                "--workers",
                str(args.workers),
                "--repeats",
                "10",
            ],
            check=True,
        )
    for name in args.names:
        run(name, source, args.out, args.example)


if __name__ == "__main__":
    main()
