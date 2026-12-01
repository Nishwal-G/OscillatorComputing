"""Continuous phase-coded words for the six-rower finalists. Run from project root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
os.environ["ROWERS_RECORD_EVENTS"] = "1"
os.environ.pop("ROWERS_TEST_R3_REFERENCE", None)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rowerlib.simulation import load_configuration, run_simulation
from rowerlib.eventlab.analysis import phase_knots, sample_phases

RATIOS = (0, 0.25, 0.5)
BEADS = (0, 5)
DEMO = "10110010"


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def mean_vector(time, lag, start, stop):
    i, j = np.searchsorted(time, [start, stop])
    if j - i < 2 or not np.isfinite(lag[i:j]).all():
        return complex(np.nan, np.nan)
    return np.mean(np.exp(1j * lag[i:j]))


def decode(ref, pulse):
    z = pulse * np.conj(ref)
    angle = np.degrees(np.angle(z)) if abs(z) > 1e-12 else np.nan
    return angle, int(angle > 0) if np.isfinite(angle) else -1


def read_timing(base, cache, cell, out):
    from .phase_circles import locate

    p = cell["protocol"]
    task = read(base / "tasks" / (cell["id"] + "_r000_high_base.json"))
    period = task["configuration"]["drives"][0]["period"]
    event = p["phase"]["time"]
    durations = [
        k
        for k in (8, 16, 32, 64, 128, 256, 512)
        if event - k * period / 2 > task["configuration"]["drives"][0]["start"]
        and event + k * period < p["phase"]["post"][1]
    ]
    rows = []
    for rep in range(read(base / "plan.json")["runs"]):
        for rho in RATIOS:
            for step in (-45, 45):
                path = locate(
                    cache,
                    base,
                    cell["id"],
                    rep,
                    -60,
                    rho / p["control_ratio"],
                    step,
                    p["fractions"],
                )
                with np.load(path) as z:
                    t = z["time"]
                    lag = z["phase"][:, 5] - z["clock"]
                for k in durations:
                    h = k * period
                    ref = mean_vector(t, lag, event - h / 2, event)
                    pulse = mean_vector(t, lag, event + h / 2, event + h)
                    angle, bit = decode(ref, pulse)
                    rows.append(
                        (
                            rep,
                            rho,
                            step,
                            k,
                            angle,
                            abs(ref),
                            abs(pulse),
                            bit == int(step > 0),
                        )
                    )
    d = pd.DataFrame(
        rows, columns="repeat gate step cycles angle ref_R pulse_R correct".split()
    )
    d.to_csv(out / "timing.csv", index=False)
    fig, ax = plt.subplots()
    for rho, g in d.groupby("gate"):
        ax.plot(g.groupby("cycles").correct.mean(), "o-", label=str(rho))
    ax.set(
        xlabel="Carrier cycles per pulse",
        ylabel="Bead 5 isolated-step accuracy",
        ylim=(-0.02, 1.02),
    )
    ax.legend(title="Control / input")
    fig.tight_layout()
    fig.savefig(out / "timing.png", dpi=160)
    plt.close(fig)
    perf = (
        d[d.gate == 0.5]
        .groupby(["cycles", "step"])
        .correct.mean()
        .unstack()
        .min(axis=1)
    )
    # Two successive tested lengths must pass for each polarity. Use the longer
    # of the pair as our conservative first message duration.
    for a, b in zip(durations, durations[1:]):
        if min(perf[a], perf[b]) >= 0.9:
            return b
    return None


def random_word(seed):
    rng = np.random.default_rng(seed)
    # All four blocks carry both symbols equally often.
    return "".join(
        str(bit) for _ in range(4) for bit in rng.permutation([0] * 4 + [1] * 4)
    )


def job_list(repeats, k):
    for rho in RATIOS:
        yield "demo", 0, DEMO, [rho] * len(DEMO), k
    for r in range(repeats):
        word = random_word(870100 + r)
        for n in sorted(set([k, max(2, k // 2), max(2, k // 4)])):
            for rho in RATIOS:
                yield "random", r, word, [rho] * len(word), n
        gates = np.repeat([0.0, 0.5, 0.0, 0.5], 8)
        yield "switch", r, word, list(gates), k


def simulate(job, cfg, out, engine):
    kind, r, word, gates, k = job
    label = f"{kind}_r{r:02}_k{k}_gate{max(gates):g}"
    folder = out / label
    folder.mkdir(exist_ok=True)
    done = folder / "bits.csv"
    if done.exists() and (folder / "trace.npz").exists():
        return pd.read_csv(done)
    cfg = deepcopy(cfg)
    input_drive, control = cfg["drives"]
    period = input_drive["period"]
    h = k * period
    cfg["seed"] = (1760200000 if kind == "demo" else 1760210000) + r
    t0 = input_drive["start"] + np.ceil(40 / period) * period
    end = t0 + 2 * len(word) * h + 2 * period
    drives = []

    def add(template, start, stop, amp, shift=0):
        drives.append(
            dict(
                template,
                start=float(start),
                stop=float(stop),
                amplitude=float(amp),
                phase=float(template["phase"] + np.radians(shift)),
            )
        )

    amp = input_drive["amplitude"]
    add(input_drive, input_drive["start"], t0, amp)
    # Merge constant gate segments to keep the drive list small.
    gate_start = control["start"]
    for i, rho in enumerate(gates):
        if i == len(word) - 1 or gates[i + 1] != rho:
            stop = end if i == len(word) - 1 else t0 + 2 * (i + 1) * h
            add(control, gate_start, stop, rho * amp)
            gate_start = stop
    for i, ch in enumerate(word):
        start = t0 + 2 * i * h
        add(input_drive, start, start + h, amp)
        stop = t0 + 2 * (i + 1) * h if i < len(word) - 1 else end
        add(input_drive, start + h, stop, amp, 45 if ch == "1" else -45)
    cfg.update(drives=drives, total_time=end)
    descriptor = folder / "task.json"
    dump(descriptor, dict(configuration=cfg, word=word, gates=gates, cycles=k))
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        raw = Path(tmp) / "raw"
        try:
            run_simulation(load_configuration(descriptor), str(engine), raw)
            (ev,) = raw.rglob("*.events.csv")
            time = np.arange(0, end, period / 24)
            ph = sample_phases(phase_knots(ev, cfg["num_beads"]), time)
        except Exception:
            if (raw / "simulation.log").exists():
                (folder / "error.log").write_bytes(
                    (raw / "simulation.log").read_bytes()
                )
            raise
    clock = 2 * np.pi * time / period + input_drive["phase"]
    lag = ph - clock[:, None]
    rows = []
    centred = np.full(time.size, np.nan)
    for i, ch in enumerate(word):
        start = t0 + 2 * i * h
        # Give the bead half of each interval to settle. Comparing the later
        # halves removes its steady lag without telling the decoder the bit.
        for b in BEADS:
            ref = mean_vector(time, lag[:, b], start + h / 2, start + h)
            pulse = mean_vector(time, lag[:, b], start + 1.5 * h, start + 2 * h)
            angle, decoded = decode(ref, pulse)
            if b == 5 and np.isfinite(ref):
                mask = (time >= start) & (time < start + 2 * h)
                centred[mask] = np.degrees(
                    np.angle(np.exp(1j * lag[mask, b]) * np.conj(ref))
                )
            rows.append(
                (
                    kind,
                    r,
                    k,
                    1 / (2 * h),
                    i,
                    int(ch),
                    gates[i],
                    b,
                    angle,
                    abs(ref),
                    abs(pulse),
                    decoded,
                    decoded == int(ch),
                    i > 0 and gates[i] != gates[i - 1],
                )
            )
    df = pd.DataFrame(
        rows,
        columns="kind repeat cycles bit_rate index sent gate bead shift_deg ref_R pulse_R decoded correct gate_changed".split(),
    )
    np.savez_compressed(
        folder / "trace.npz", time=time, phase=ph, readout5=centred, t0=t0, h=h
    )
    tmpcsv = folder / "bits.tmp"
    df.to_csv(tmpcsv, index=False)
    tmpcsv.replace(done)
    return df


def report(out, frames, k):
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "bits.csv", index=False)
    df["failure"] = ~df.correct
    # One independent word/initial condition per repeat: average within repeat first.
    keys = ["kind", "cycles", "bit_rate", "gate", "bead", "sent", "gate_changed"]
    byword = df.groupby(keys + ["repeat"]).failure.mean().reset_index()
    byword.groupby(keys).failure.agg(["mean", "sem", "count"]).to_csv(
        out / "bit_errors.csv"
    )
    for kind in ("demo", "switch"):
        folders = sorted(out.glob(f"{kind}_r00_k{k}_gate*"))
        fig, axes = plt.subplots(
            1 + len(folders),
            1,
            sharex=True,
            figsize=(13, 2.3 * (1 + len(folders))),
            squeeze=False,
        )
        axes = axes[:, 0]
        for ax, folder in zip(axes[1:], folders):
            g = pd.read_csv(folder / "bits.csv").query("bead==5")
            with np.load(folder / "trace.npz") as z:
                u = (z["time"] - z["t0"]) / (2 * z["h"])
                ax.plot(u, z["readout5"], lw=0.55)
            for row in g.itertuples():
                ax.text(
                    row.index + 0.5,
                    155,
                    "?" if row.decoded < 0 else str(row.decoded),
                    ha="center",
                    color="black" if row.correct else "red",
                    fontsize=8,
                )
                if row.gate:
                    ax.axvspan(row.index, row.index + 1, color="green", alpha=0.08)
            ax.set(
                ylabel="Output 5 (deg)",
                ylim=(-182, 182),
                title=(
                    "Gate " + str(g.gate.iloc[0])
                    if kind == "demo"
                    else "Gate open in green · decoded bits above trace"
                ),
            )
        axes[0].step(range(len(g) + 1), list(g.sent) + [g.sent.iloc[-1]], where="post")
        axes[0].set(ylabel="Input bit", yticks=[0, 1])
        axes[-1].set(
            xlim=(0, len(g)), xlabel="Symbol interval (reference first, pulse second)"
        )
        fig.tight_layout()
        fig.savefig(out / (kind + ".png"), dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    random = df[(df.kind == "random") & (df.bead == 5)]
    for gate, g in random.groupby("gate"):
        e = (
            g.groupby(["bit_rate", "repeat"])
            .failure.mean()
            .groupby(level=0)
            .agg(["mean", "sem"])
        )
        axes[0].errorbar(
            e.index, e["mean"], yerr=e["sem"].fillna(0), marker="o", label=str(gate)
        )
    for sign, g in random[random.cycles == k].groupby("sent"):
        vals = [g[g.gate == rho].shift_deg.dropna() for rho in RATIOS]
        offset = 0.03 if sign else -0.03
        axes[1].boxplot(
            vals,
            positions=np.array(RATIOS) + offset,
            widths=0.04,
            manage_ticks=False,
            boxprops=dict(color="tab:orange" if sign else "tab:blue"),
        )
    axes[0].axhline(0.5, color="k", ls=":")
    axes[0].set(xlabel="Bits per simulation time", ylabel="Bit failure fraction")
    axes[0].legend(title="Control / input")
    axes[1].set(
        xlabel="Control / input",
        ylabel="Received shift (deg)",
        title="Blue: 0   Orange: 1",
        xticks=RATIOS,
    )
    fig.tight_layout()
    fig.savefig(out / "message_performance.png", dpi=160)
    plt.close(fig)


def main():
    import fcntl

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", default=["g025_c05", "g017_c00"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--source", type=Path)
    ap.add_argument(
        "--results", type=Path, default=Path("results/transistor_characterisation")
    )
    ap.add_argument("--out", type=Path, default=Path("results/rower_messages"))
    ap.add_argument(
        "--cycles",
        type=int,
        help="Override pilot with a specified half-symbol duration in carrier cycles",
    )
    a = ap.parse_args()
    if min(a.workers, a.repeats) < 1 or (a.cycles is not None and a.cycles < 2):
        ap.error("Invalid budget")
    rid = "shortlist_validation_20261119_105039_ErsVHy"
    candidates = (
        [a.source]
        if a.source
        else [
            Path("results/eventlab_20261110_204511") / rid,
            Path("rower_characterisation") / rid,
        ]
    )
    engine = Path("src/rowers_events").resolve()
    for name in a.names:
        src = next(
            (p for p in candidates if (p / name / "baseline/plan.json").exists()), None
        )
        if src is None:
            ap.error("Could not locate validation directory; supply --source")
        base = src / name / "baseline"
        plan = read(base / "plan.json")
        (cell,) = [c for c in plan["cells"] if np.isclose(np.degrees(c["value"]), -60)]
        template = base / "tasks" / (cell["id"] + "_r000_high_base.json")
        cfg = read(template)["configuration"]
        out = a.out / name
        out.mkdir(parents=True, exist_ok=True)
        with (out / "run.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            suggested = read_timing(base, a.results / name / "cache", cell, out)
            k = a.cycles or suggested
            if k is None:
                raise ValueError("No timing pair passed. Supply --cycles.")
            stamp = dict(
                cycles=int(k),
                repeats=a.repeats,
                engine=digest(engine),
                template=digest(template),
                driver=digest(Path(__file__)),
                implementation={
                    str(p): digest(p) for p in sorted(Path("rowerlib").rglob("*.py"))
                },
            )
            if (out / "settings.json").exists() and read(
                out / "settings.json"
            ) != stamp:
                raise ValueError("Settings changed. Use another --out.")
            dump(out / "settings.json", stamp)
            jobs = list(job_list(a.repeats, k))
            print(
                f"{name}: {k} cycles per half-symbol, {len(jobs)} trajectories",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                frames = []
                for i, f in enumerate(
                    pool.map(lambda j: simulate(j, cfg, out, engine), jobs), 1
                ):
                    frames.append(f)
                    print(f"{name}: {i}/{len(jobs)}", flush=True)
            report(out, frames, k)
            print(f"Reports ready: {out}", flush=True)


if __name__ == "__main__":
    main()
