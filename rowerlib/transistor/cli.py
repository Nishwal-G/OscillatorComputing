"""One front door for the six-bead experiment and its reference measurements."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "reference/six_bead_T"
DEVICES = ROOT / "configs/six_bead_T"


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return value


def simulate_word(args):
    from . import messages
    import matplotlib.pyplot as plt
    import numpy as np

    engine = ROOT / "src/rowers_events"
    if not engine.is_file():
        raise SystemExit("Build the event recorder first: bash BUILD_EVENTS.sh")
    if not args.word or set(args.word) - {"0", "1"}:
        raise SystemExit("--word must be a nonempty string of zeros and ones")
    if not np.isfinite(args.gate) or args.gate < 0 or args.cycles_per_half < 2:
        raise SystemExit(
            "Use a finite nonnegative gate and at least two cycles per half."
        )

    # Each invocation gets its own directory. Different words can have the same
    # length and gate, so the old campaign cache key alone cannot identify a word.
    args.out.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.device + "-", dir=args.out))
    config = json.loads((DEVICES / (args.device + ".json")).read_text())
    job = ("demo", 0, args.word, [args.gate] * len(args.word), args.cycles_per_half)
    frame = messages.simulate(job, config, out, engine)
    received = frame.loc[frame.bead == 5]
    folder = next(out.glob("demo_*"))
    with np.load(folder / "trace.npz") as trace:
        x = (trace["time"] - trace["t0"]) / (2 * trace["h"])
        fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
        ax.plot(x, trace["readout5"], lw=0.7)
        for row in received.itertuples():
            # Only the last quarter enters the pulse read. Shade it on the trace.
            ax.axvspan(row.index + 0.75, row.index + 1, color="steelblue", alpha=0.12)
        ax.axhline(0, color="grey", lw=0.7)
        ax.set(
            xlabel="Symbol interval (shading marks pulse read)",
            ylabel="Bead 5 shift (degrees)",
            xlim=(0, len(args.word)),
            title=f"{args.device}   sent {args.word}",
        )
        fig.savefig(folder / "word.png", dpi=160)
        plt.close(fig)
    decoded = "".join("?" if b < 0 else str(b) for b in received.decoded)
    print(
        f"Sent     {args.word}\nReceived {decoded}\nErrors   {(~received.correct).sum()}/{len(received)}"
    )
    print(folder)


def prepare_finalists(run):
    from . import search

    # Export the same task descriptions as select(), with the published coordinates.
    # Stage the whole directory so an interrupted export cannot look complete.
    if run.exists():
        raise SystemExit(f"Choose a new run directory; {run} already exists.")
    run.parent.mkdir(parents=True, exist_ok=True)
    selection = json.loads((REFERENCE / "selection.json").read_text())
    selection["report"] = Path(selection["report"]).name
    with tempfile.TemporaryDirectory(dir=run.parent) as temporary:
        stage = Path(temporary) / "run"
        report = stage / selection["report"]
        for name in selection["names"]:
            config = json.loads((DEVICES / (name + ".json")).read_text())
            search.export(name, config, report, selection["repeats"])
        shutil.copyfile(REFERENCE / "validation.csv", report / "validation.csv")
        search.write(stage / "selection.json", selection)
        stage.rename(run)
    print(run / selection["report"])


def main(argv):
    parser = argparse.ArgumentParser(prog="python rowers.py transistor")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        (
            "figures",
            "redraw the operating grid and geometry analysis from saved tables",
        ),
        ("message", "transmit one word using a published layout"),
        ("prepare", "export the published finalists into a fresh run directory"),
        ("benchmark", "replay the seven-bead force benchmark"),
        ("search", "run or resume the Metropolis chains"),
        ("validate", "rank chain winners on fresh seeds and export finalists"),
        (
            "characterise",
            "measure locking, isolated steps, switching and continuous words",
        ),
        ("sweep", "measure the dense gate response and its slope"),
        ("grid", "complete the five-rate, ten-gate message grid"),
        ("proposals", "recover all scored geometries from the chain checkpoints"),
    ]:
        child = sub.add_parser(name, help=help_text)
        if name in ("figures", "message"):
            child.add_argument("--out", type=Path, default=Path("results") / name)
        else:
            child.add_argument("--run", type=Path, default=Path("results/six_bead_T"))
        if name in ("benchmark", "search", "validate", "characterise", "sweep", "grid"):
            child.add_argument("--workers", type=positive, default=1)
        if name == "search":
            child.add_argument("--chains", type=positive, default=48)
            child.add_argument("--iterations", type=positive, default=1000)
        if name == "message":
            child.add_argument(
                "--device",
                choices=sorted(p.stem for p in DEVICES.glob("*.json")),
                default="chain_28",
            )
            child.add_argument("--word", default="10110010")
            child.add_argument("--gate", type=float, default=0.5)
            child.add_argument("--cycles-per-half", type=positive, default=16)
    a = parser.parse_args(argv)
    # The original drivers expect the repository root. Resolve user paths before
    # entering it so a caller can save a run anywhere on disk.
    for key in ("run", "out"):
        if hasattr(a, key):
            setattr(a, key, getattr(a, key).resolve())
    if hasattr(a, "run") and (a.run == REFERENCE or REFERENCE in a.run.parents):
        parser.error("Choose a working directory outside the published reference data.")
    if a.command == "message":
        return simulate_word(a)
    if a.command == "prepare":
        return prepare_finalists(a.run)
    if a.command == "figures":
        from .report import figures

        return figures(REFERENCE, a.out)
    if a.command in ("search", "validate", "characterise", "benchmark"):
        stage = {"validate": "select", "characterise": "reports"}.get(
            a.command, a.command
        )
        cmd = [
            "six_bead_campaign/campaign.py",
            stage,
            "--out",
            str(a.run),
            "--workers",
            str(a.workers),
        ]
        if stage == "search":
            cmd += ["--chains", str(a.chains), "--iterations", str(a.iterations)]
        elif stage == "benchmark":
            cmd += ["--replay-reference"]
    elif a.command == "sweep":
        selection = json.loads((a.run / "selection.json").read_text())
        names = [n for n in selection["names"] if n != "start_T"]
        if not names:
            parser.error("The run has no selected finalists.")
        cmd = [
            "sweep_gate.py",
            "--report",
            str(a.run / Path(selection["report"]).name),
            "--names",
            *names,
            "--out",
            str(a.run / "gate_sweep"),
            "--workers",
            str(a.workers),
        ]
    else:
        cmd = [
            "six_bead_followup.py",
            "heat" if a.command == "proposals" else "grid",
            "--root",
            str(a.run),
        ]
        if a.command == "grid":
            cmd += ["--workers", str(a.workers)]
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
