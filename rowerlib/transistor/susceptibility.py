"""Run from the HydrodynamicCiliaryCoupling repository root."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import assays as assay
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def measure(report, name, out, args):
    base = report / "source" / name / "baseline"
    old = report / "characterisation" / name
    plan = assay.read(base / "plan.json")
    cells = {round(np.degrees(c["value"])): c["id"] for c in plan["cells"]}
    protocol = next(c["protocol"] for c in plan["cells"] if c["id"] == cells[-60])
    full = protocol["control_ratio"]
    exe = Path("src/rowers_events").resolve()
    assay.ENGINE_HASH = assay.digest(exe)
    h = hashlib.sha256()
    for path in sorted((base / "tasks").glob("*.json")):
        h.update(path.read_bytes())
    stamp = dict(
        engine=assay.ENGINE_HASH,
        tasks=h.hexdigest(),
        script=assay.digest(Path(assay.__file__)),
        rowerlib={
            str(p): assay.digest(p) for p in sorted(Path("rowerlib").rglob("*.py"))
        },
    )
    # Keep original reports read-only. Changed simulation inputs get a fresh cache.
    token = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:20]
    dest = out / name / token
    (dest / "cache").mkdir(exist_ok=True, parents=True)
    (dest / "provenance.json").write_text(json.dumps(stamp, indent=2))
    reuse = (old / "cache/provenance.json").exists() and assay.read(
        old / "cache/provenance.json"
    ) == stamp
    old_rows = {}
    csv = old / "full/response_per_repeat.csv"
    if reuse and csv.exists():
        for row in (
            pd.read_csv(csv)
            .query("theta == -60 and bead == 5 and abs(step) == 45")
            .itertuples()
        ):
            old_rows[row.repeat, round(row.Fc_over_Fi, 9), row.step] = (
                row.delta_deg,
                row.post_coherence,
                row.R,
            )
    grid = sorted(set(round(g, 9) for g in args.gates))
    if any(not np.isfinite(g) or g < 0 or g > full for g in grid) or len(grid) < 2:
        raise ValueError(f"Use at least two distinct gates within [0,{full}]")

    def pair(rep, g):
        fractions = g / full

        def phase(d):
            point = (-60, fractions, d)
            task = assay.make_task(base, cells, rep, point)
            return assay.get_phase(task, base, cells, dest, exe, rep, point)

        baseline = None
        rows = []
        for d in (-45, 45):
            values = old_rows.get((rep, g, d))
            if values is None:
                if baseline is None:
                    baseline = phase(0)
                (record,) = [
                    v
                    for v in assay.response(baseline, phase(d), protocol, d)
                    if v[0] == 5
                ]
                values = record[1], record[4], record[5]
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Undefined phase metric at {name}, repeat {rep}, gate {g}, step {d}"
                )
            rows.append((name, rep, g, d, *values))
        return rows

    jobs = [(r, g) for r in range(args.repeats) for g in grid]
    print(
        f"{name}: {len(jobs)} repeat/gate pairs, archived CSV reuse={reuse and csv.exists()}",
        flush=True,
    )
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(pair, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if i % 10 == 0 or i == len(jobs):
                print(f"{name}: {i}/{len(jobs)} pairs", flush=True)
    return pd.DataFrame(
        rows, columns="geometry repeat g step delta_deg coherence R".split()
    )


def plot(data, out):
    groups = list(data.groupby("geometry", sort=False))
    fig, axes = plt.subplots(
        3, len(groups), figsize=(4.6 * len(groups), 9), squeeze=False, sharex=True
    )
    slopes = []
    for col, (name, df) in enumerate(groups):
        signed = df.coherence * np.sin(np.deg2rad(df.delta_deg)) / np.sin(np.pi / 4)
        branches = df.assign(value=signed).pivot(
            index=["repeat", "g"], columns="step", values="value"
        )
        plus, minus = branches[45].unstack(), -branches[-45].unstack()
        transfer = (plus + minus) / 2
        locking = df[df.step == 45].pivot(index="repeat", columns="g", values="R")
        g = transfer.columns.to_numpy()
        for row, curves in enumerate(
            [
                [(locking, "Locking R"), (transfer, "Phase transfer S")],
                [(plus, "+45° transfer"), (minus, "−45° transfer")],
            ]
        ):
            for frame, label in curves:
                axes[row, col].errorbar(
                    g,
                    frame.mean(),
                    yerr=frame.sem() if len(frame) > 1 else None,
                    marker=".",
                    label=label,
                )
        for frame, label in [(locking, "Locking R"), (transfer, "Phase transfer S")]:
            diff = np.diff(frame.to_numpy(), axis=1) / np.diff(g)
            mean = diff.mean(axis=0)
            sem = (
                diff.std(axis=0, ddof=1) / np.sqrt(len(diff))
                if len(diff) > 1
                else np.full_like(mean, np.nan)
            )
            axes[2, col].errorbar(
                (g[1:] + g[:-1]) / 2,
                mean,
                yerr=sem if len(diff) > 1 else None,
                marker=".",
                label=label,
            )
            slopes.extend(
                zip([name] * len(mean), [label] * len(mean), g[:-1], g[1:], mean, sem)
            )
        axes[0, col].set_title(name)
        axes[2, col].axhline(0, color="gray", lw=0.7)
        axes[2, col].set_xlabel("Control / input force")
    for row, label in enumerate(
        ["Response", "Sign-corrected transfer", "Slope per unit force ratio"]
    ):
        axes[row, 0].set_ylabel(label)
        axes[row, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "susceptibility.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(
        slopes, columns="geometry metric g_low g_high slope paired_sem".split()
    ).to_csv(out / "slopes.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path)
    p.add_argument("--names", nargs="+", default=["chain_28", "chain_12", "chain_29"])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument(
        "--gates",
        type=float,
        nargs="+",
        default=[i / 40 for i in range(11)] + [0.2125, 0.2875, 0.325, 0.4, 0.5],
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.workers < 1 or not 1 <= a.repeats <= 10:
        p.error("Use positive workers and 1–10 repeats.")
    report = (
        a.report
        or Path("results/six_bead_T")
        / Path(assay.read(Path("results/six_bead_T/selection.json"))["report"]).name
    )
    out = a.out or report / "gate_sweep"
    out.mkdir(exist_ok=True, parents=True)
    os.environ["ROWERS_RECORD_EVENTS"] = "1"
    os.environ.pop("ROWERS_TEST_R3_REFERENCE", None)
    data = pd.concat([measure(report, n, out, a) for n in a.names]).sort_values(
        ["geometry", "repeat", "g", "step"]
    )
    data.to_csv(out / "per_repeat.csv", index=False)
    plot(data, out)
    print(out.resolve(), flush=True)


if __name__ == "__main__":
    main()
