"""Run from the project root using its Python environment and event-enabled engine."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd()
NAMES = ("g017_c00", "g025_c05", "original")
BEADS = (5,)
FRACTIONS = (0, 0.35, 0.5, 0.65, 1)
THETAS = (-70, -65, -60, -55, -50, 0)
NOMINAL = -60


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def line(ax, frame, x, y, label):
    g = frame.groupby(x)[y].agg(["mean", "sem"]).sort_index()
    ax.errorbar(g.index, g["mean"], yerr=g["sem"].fillna(0), marker="o", label=label)


def archive_figures(base, dest):
    cfg = read(base / "score.json")["configuration"]
    fig, ax = plt.subplots()
    x, y = np.array(cfg["reference_x"]), np.array(cfg["reference_y"])
    angles = np.radians(cfg["angles_deg"])
    for i in range(len(x)):
        dx, dy = np.cos(angles[i]), np.sin(angles[i])
        ax.plot([x[i] - dx, x[i] + dx], [y[i] - dy, y[i] + dy], lw=3)
        ax.annotate(str(i), (x[i], y[i]), xytext=(4, 5), textcoords="offset points")
    ax.set(
        aspect="equal",
        xlabel="Reference x",
        ylabel="Reference y",
        title="Rower centres and stroke orientations",
    )
    ax.margins(0.15)
    savefig(fig, dest / "geometry.png")


def design(profile):
    # Keys are initial control offset, fraction of full gate, input step in degrees.
    if profile == "smoke":
        return [(NOMINAL, 1, d) for d in (0, -45, 45)]
    points = set()
    for theta in [NOMINAL] if profile == "curves" else THETAS:
        for f in FRACTIONS:
            for d in (0, -45, 45):
                points.add((NOMINAL if f == 0 else theta, f, d))
    for f in (0.25, 0.425, 0.575, 0.8):
        for d in (0, -45, 45):
            points.add((NOMINAL, f, d))
    if profile == "curves":
        return sorted(points)
    for f in (0, 1):
        for d in (-90, -60, -30, -15, 15, 30, 60, 90):
            points.add((NOMINAL, f, d))
    return sorted(points)


def template(base, cells, theta, rep, mode):
    return base / "tasks" / f"{cells[theta]}_r{rep:03}_{mode}.json"


def key(f, d, theta, rep):
    return f"r{rep:03}_theta{theta}_f{f:g}_step{d}"


def make_task(base, cells, rep, point):
    theta, f, d = point
    mode = "high_base" if d == 0 else ("high_negative" if d < 0 else "high_positive")
    t = read(template(base, cells, theta, rep, mode))
    cfg = t["configuration"]
    high = next(v["amplitude"] for v in cfg["drives"] if v["targets"] == [2])
    for v in cfg["drives"]:
        if v["targets"] == [2]:
            v["amplitude"] = high * f
        elif d and v["targets"] == [0] and v["start"] == t["protocol"]["phase"]["time"]:
            v["phase"] = cfg["drives"][0]["phase"] + np.radians(d)
    t["id"] = key(f, d, theta, rep)
    return t


def get_phase(t, base, cells, dest, exe, rep, point):
    theta, f, d = point
    cached = dest / "cache" / (t["id"] + ".npz")
    if cached.exists():
        return cached
    if d in ("cycle", "control_only"):
        mode = "cycles" if d == "cycle" else d
    elif f in (0, 1) and d in (-45, 0, 45):
        mode = (
            ("high" if f else "low")
            + "_"
            + {-45: "negative", 0: "base", 45: "positive"}[d]
        )
    elif d == 0 and f in FRACTIONS:
        mode = f"transfer_{FRACTIONS.index(f)}"
    else:
        mode = None
    if mode:
        src = template(base, cells, theta, rep, mode)
        folder = base / "runs" / src.stem
        if (folder / "complete.json").exists() and (
            folder / "event_phases.npz"
        ).exists():
            stamp = read(folder / "complete.json")
            if (
                stamp.get("task_sha256") == digest(src)
                and stamp.get("exe_sha256") == ENGINE_HASH
            ):
                return folder / "event_phases.npz"
    # Only crossing phases are required downstream. Run the same solver and
    # crossing reconstruction as Eventlab, bypassing expensive all-bead window reports.
    from rowerlib.simulation import load_configuration, run_simulation
    from rowerlib.eventlab.analysis import phase_knots, sample_phases

    with tempfile.TemporaryDirectory(dir=dest / "cache", prefix=t["id"] + "_") as tmp:
        tmp = Path(tmp)
        taskfile = tmp / "task.json"
        taskfile.write_text(json.dumps(t))
        cfg = load_configuration(taskfile)
        try:
            run_simulation(cfg, str(exe), tmp / "raw")
        except Exception:
            log = tmp / "raw" / "simulation.log"
            if log.exists():
                (dest / "cache" / (t["id"] + ".error.log")).write_bytes(
                    log.read_bytes()
                )
            raise
        events = list((tmp / "raw").rglob("*.events.csv"))
        if len(events) != 1:
            raise RuntimeError(
                f"Expected one event file in {tmp}; check event-enabled engine"
            )
        drive = cfg.values["drives"][0]
        time = np.arange(0, cfg.values["total_time"], drive["period"] / 24)
        ph = sample_phases(phase_knots(events[0], cfg.n), time)
        np.savez_compressed(
            tmp / "ph.npz",
            time=time,
            phase=ph,
            clock=2 * np.pi * time / drive["period"] + drive["phase"],
        )
        os.replace(tmp / "ph.npz", cached)
    return cached


def response(base, shifted, protocol, d):
    with np.load(base) as a, np.load(shifted) as b:
        t = a["time"]
        if not np.array_equal(t, b["time"]):
            raise ValueError("Paired time grids differ")
        ph, other = a["phase"], b["phase"]
        result = []
        for bead in BEADS:
            diff = other[:, bead] - ph[:, bead]

            def vector(window, signal):
                sel = (t >= window[0]) & (t < window[1])
                v = signal[sel]
                return (
                    np.mean(np.exp(1j * v))
                    if v.size and np.isfinite(v).all()
                    else complex(np.nan, np.nan)
                )

            pre = vector(protocol["phase"]["pre"], diff)
            post = vector(protocol["phase"]["post"], diff)
            z = post * np.conj(pre)
            delta = np.degrees(np.angle(z)) if abs(z) > 1e-12 else np.nan
            R = abs(vector(protocol["stationary"]["window"], ph[:, bead] - a["clock"]))
            result.append((bead, delta, delta / d, abs(pre), abs(post), R))
    return result


def cycle(path, t, dest, rep):
    from rowerlib.eventlab.analysis import metrics
    from collections import deque

    cfg, p = t["configuration"], t["protocol"]
    period = cfg["drives"][0]["period"]
    c = p["criteria"]
    window, stride, dwell = [
        p["cycles"][k] for k in ("window", "stride", "dwell_windows")
    ]
    rows = []
    with np.load(path) as z:
        time, ph, clock = z["time"], z["phase"], z["clock"]
        if rep == 0:
            fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
            edges = [b["start"] for b in t["blocks"]] + [t["blocks"][-1]["stop"]]
            axes[0].step(
                edges,
                [b["amplitude"] for b in t["blocks"]] + [t["blocks"][-1]["amplitude"]],
                where="post",
            )
            axes[0].set_ylabel("Control force")
            for ax, b in zip(axes[1:], BEADS):
                ax.plot(time, (ph[:, b] - clock) / (2 * np.pi), lw=0.7)
                ax.set_ylabel(f"Bead {b} lag (cycles)")
            axes[-1].set_xlabel("Simulation time")
            savefig(fig, dest / "switching_trace.png")
        for block in t["blocks"][1:]:
            history = {b: deque(maxlen=dwell) for b in BEADS}
            latency = {b: np.nan for b in BEADS}
            for start in np.arange(
                block["start"], block["stop"] - window + 1e-9, stride
            ):
                lo, hi = np.searchsorted(time, [start, start + window])

                def measure(b):
                    return metrics(time[lo:hi], ph[lo:hi, b], clock[lo:hi], period, c)

                input_ok = measure(0)["locked"]
                for b in BEADS:
                    if np.isfinite(latency[b]):
                        continue
                    m = measure(b)
                    ok = (
                        m["locked"]
                        if block["on"]
                        else m["valid"] and m["R"] <= c["off_max"]
                    )
                    history[b].append(ok and input_ok)
                    if len(history[b]) == dwell and all(history[b]):
                        latency[b] = start + window - block["start"]
                if all(np.isfinite(list(latency.values()))):
                    break
            for b in BEADS:
                rows.append(
                    (
                        rep,
                        b,
                        block["index"],
                        block["on"],
                        latency[b],
                        np.isfinite(latency[b]),
                    )
                )
    return rows


def plots(df, dest, profile):
    df.to_csv(dest / "response_per_repeat.csv", index=False)
    summary = df.groupby(["theta", "fraction", "Fc_over_Fi", "step", "bead"])[
        ["delta_deg", "T", "pre_coherence", "post_coherence", "R"]
    ].agg(["mean", "sem", "count"])
    summary.to_csv(dest / "response_summary.csv")
    nominal = df[df.theta == NOMINAL]
    if profile != "smoke":
        fig, ax = plt.subplots()
        widths = []
        for b in BEADS:
            g = nominal[(nominal.bead == b) & (nominal.step == 45)]
            line(ax, g, "Fc_over_Fi", "R", f"Bead {b}")
            curve = g.groupby("Fc_over_Fi").R.mean().sort_index()
            x, y = curve.index.to_numpy(), curve.to_numpy()
            hits = []
            for fraction in (0.1, 0.5, 0.9):
                target = y[0] + fraction * (y[-1] - y[0])
                ix = np.flatnonzero((y[:-1] < target) & (y[1:] >= target))
                val = np.nan
                if len(ix) == 1 and y[-1] > y[0]:
                    i = ix[0]
                    val = x[i] + (target - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
                hits.append(val)
            widths.append((b, y[0], y[-1], *hits, hits[2] - hits[0]))
        ax.set(
            xlabel="Control / input force",
            ylabel="Locking R",
            title="Fixed initial offset −60°",
        )
        ax.legend()
        savefig(fig, dest / "locking.png")
        pd.DataFrame(
            widths, columns="bead R_off R_full x10 x50 x90 width_10_90".split()
        ).to_csv(dest / "locking_crossings.csv", index=False)
    fig, axes = plt.subplots(2, 1, squeeze=False, figsize=(10, 7), sharex=True)
    for col, b in enumerate(BEADS):
        sub = nominal[(nominal.bead == b) & (nominal.step.abs() == 45)]
        for step, g in sub.groupby("step"):
            line(axes[0, col], g, "Fc_over_Fi", "T", f"{step:+}°")
            line(axes[1, col], g, "Fc_over_Fi", "post_coherence", f"{step:+}°")
        axes[0, col].set(title=f"Bead {b}", ylabel="Phase transmission")
        axes[1, col].set(
            xlabel="Control / input force", ylabel="Paired phase consistency"
        )
        axes[0, col].legend()
    savefig(fig, dest / "transmission.png")
    if profile != "full":
        return
    fig, axes = plt.subplots(1, 1, squeeze=False, figsize=(10, 4))
    for ax, b in zip(axes.flat, BEADS):
        for f in (0, 1):
            g = nominal[(nominal.bead == b) & (nominal.fraction == f)]
            line(ax, g, "step", "delta_deg", "OFF" if f == 0 else "ON")
        ax.plot([-90, 90], [-90, 90], "k:", lw=0.8)
        ax.set(
            title=f"Output {b}",
            xlabel="Input step (degrees)",
            ylabel="Output shift (degrees)",
        )
        ax.legend()
    savefig(fig, dest / "input_output.png")
    # Plot at measured coordinates (the final offset is 50 degrees from its neighbour).
    fig, axes = plt.subplots(1, 1, squeeze=False, figsize=(11, 4), sharey=True)
    for ax, b in zip(axes.flat, BEADS):
        g = df[(df.bead == b) & (df.step.abs() == 45)]
        surface = g.groupby(["theta", "Fc_over_Fi", "step"])["T"].mean()
        weak = surface.groupby(level=[0, 1]).min().rename("weaker").reset_index()
        R = g.groupby(["theta", "Fc_over_Fi"]).R.mean().reset_index()
        weak = weak.merge(R, on=["theta", "Fc_over_Fi"])
        sc = ax.scatter(
            weak.Fc_over_Fi,
            weak.theta,
            c=weak.weaker,
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            s=110,
        )
        locked = weak[weak.R >= 0.95]
        ax.scatter(
            locked.Fc_over_Fi,
            locked.theta,
            facecolors="none",
            edgecolors="black",
            s=150,
        )
        ax.set(
            title=f"Bead {b}, rings mark mean R ≥ 0.95",
            xlabel="Control / input force",
            ylabel="Initial offset (degrees)",
        )
    fig.colorbar(
        sc,
        ax=list(axes.flat),
        label="Weaker signed transmission (colour clipped at ±1)",
    )
    fig.savefig(dest / "operating_map.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=["archive", "smoke", "curves", "full"])
    ap.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Extracted shortlist validation directory",
    )
    ap.add_argument(
        "--out", type=Path, default=Path("results/transistor_characterisation")
    )
    ap.add_argument("--names", nargs="+", default=list(NAMES[:2]))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    os.environ["ROWERS_RECORD_EVENTS"] = "1"
    os.environ.pop("ROWERS_TEST_R3_REFERENCE", None)
    exe = ROOT / "src/rowers_events"
    global ENGINE_HASH
    if args.profile != "archive":
        ENGINE_HASH = digest(exe)
    if args.workers < 1 or not 1 <= args.repeats <= 10:
        ap.error("Use positive workers and 1–10 archived seeds")
    for name in args.names:
        base = args.source.resolve() / name / "baseline"
        dest = args.out.resolve() / name
        dest.mkdir(exist_ok=True, parents=True)
        archive_figures(base, dest)
        if args.profile == "archive":
            continue
        plan = read(base / "plan.json")
        cells = {round(np.degrees(c["value"])): c["id"] for c in plan["cells"]}
        cache = dest / "cache"
        cache.mkdir(exist_ok=True)
        # Stamp ties reusable phases to the archived templates and local engine/phase code.
        h = hashlib.sha256()
        for path in sorted((base / "tasks").glob("*.json")):
            h.update(path.read_bytes())
        stamp = {
            "engine": ENGINE_HASH,
            "tasks": h.hexdigest(),
            "script": digest(Path(__file__)),
            "rowerlib": {
                str(p.relative_to(ROOT)): digest(p)
                for p in sorted((ROOT / "rowerlib").rglob("*.py"))
            },
        }
        stampfile = cache / "provenance.json"
        if stampfile.exists() and read(stampfile) != stamp:
            raise RuntimeError("Inputs changed; select a fresh --out")
        stampfile.write_text(json.dumps(stamp, indent=2))
        points = design(args.profile)
        reps = 1 if args.profile == "smoke" else args.repeats
        jobs = [(r, p) for r in range(reps) for p in points]
        if args.profile == "full":
            jobs.extend(
                (r, (NOMINAL, 1, m))
                for r in range(reps)
                for m in ("cycle", "control_only")
            )
        print(f"{name}: {len(jobs)} trajectory requests before reuse", flush=True)

        def work(job):
            r, p = job
            if p[2] in ("cycle", "control_only"):
                task = read(
                    template(
                        base, cells, NOMINAL, r, "cycles" if p[2] == "cycle" else p[2]
                    )
                )
            else:
                task = make_task(base, cells, r, p)
            return get_phase(task, base, cells, dest, exe, r, p)

        from concurrent.futures import as_completed

        files = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            fut = {pool.submit(work, j): j for j in jobs}
            for i, future in enumerate(as_completed(fut), 1):
                files[fut[future]] = future.result()
                if i % 10 == 0 or i == len(jobs):
                    print(f"{name}: {i}/{len(jobs)} ready", flush=True)
        rows = []
        protocol = plan["cells"][0]["protocol"]
        for r in range(reps):
            for theta, f, d in points:
                if not d:
                    continue
                path = files[r, (theta, f, d)]
                for b, delta, tr, pre, post, R in response(
                    files[r, (theta, f, 0)], path, protocol, d
                ):
                    for angle in (
                        THETAS
                        if args.profile == "full" and f == 0 and abs(d) == 45
                        else [theta]
                    ):
                        rows.append(
                            (
                                angle,
                                f,
                                f * protocol["control_ratio"],
                                d,
                                r,
                                b,
                                delta,
                                tr,
                                pre,
                                post,
                                R,
                            )
                        )
        report = dest / args.profile
        report.mkdir(exist_ok=True)
        plots(
            pd.DataFrame(
                rows,
                columns="theta fraction Fc_over_Fi step repeat bead delta_deg T pre_coherence post_coherence R".split(),
            ),
            report,
            args.profile,
        )
        if args.profile == "full":
            control = []
            fig, axes = plt.subplots(2, 1, figsize=(9, 6))
            for r in range(reps):
                with np.load(files[r, (NOMINAL, 1, "control_only")]) as z:
                    lo, hi = protocol["stationary"]["window"]
                    mask = (z["time"] >= lo) & (z["time"] < hi)
                    for b in BEADS:
                        lag = z["phase"][:, b] - z["clock"]
                        control.append((r, b, abs(np.mean(np.exp(1j * lag[mask])))))
                        if r == 0:
                            axes[0].plot(
                                z["time"], lag / (2 * np.pi), label=f"Bead {b}"
                            )
            pd.DataFrame(control, columns=["repeat", "bead", "control_only_R"]).to_csv(
                report / "control_only.csv", index=False
            )
            axes[0].set(
                ylabel="Lag (cycles)", title="Full control alone, input drive absent"
            )
            axes[0].legend()
            for f in (0, 1):
                with (
                    np.load(files[0, (NOMINAL, f, 0)]) as a,
                    np.load(files[0, (NOMINAL, f, 45)]) as z,
                ):
                    for b in BEADS:
                        paired = np.angle(
                            np.exp(1j * (z["phase"][:, b] - a["phase"][:, b]))
                        )
                        axes[1].plot(
                            z["time"],
                            np.degrees(paired),
                            lw=0.7,
                            label=f"Gate {f}, bead {b}",
                        )
            axes[1].axvline(protocol["phase"]["time"], color="k", ls=":")
            axes[1].set(
                xlabel="Simulation time",
                ylabel="Paired shift (deg)",
                title="Response to a +45° input step",
            )
            axes[1].legend()
            savefig(fig, report / "phase_traces.png")
            rows = []
            for r in range(reps):
                t = read(template(base, cells, NOMINAL, r, "cycles"))
                rows.extend(cycle(files[r, (NOMINAL, 1, "cycle")], t, report, r))
            latency = pd.DataFrame(
                rows,
                columns="repeat bead block on confirmation_delay confirmed".split(),
            )
            latency.to_csv(report / "switching.csv", index=False)
            fig, axes = plt.subplots(1, 1, squeeze=False, figsize=(10, 4), sharey=True)
            for ax, b in zip(axes.flat, BEADS):
                for on, g in latency[latency.bead == b].groupby("on"):
                    times = np.sort(g.confirmation_delay.dropna())
                    ax.step(
                        np.r_[0, times],
                        np.arange(len(times) + 1) / len(g),
                        where="post",
                        label="Opening" if on else "Closing",
                    )
                ax.set(
                    xlabel="Time since gate change",
                    ylabel="Fraction of transitions confirmed",
                    title=f"Output {b}",
                    ylim=(0, 1.03),
                )
                ax.legend()
            savefig(fig, report / "switching_delays.png")
        print(report, flush=True)


if __name__ == "__main__":
    main()
