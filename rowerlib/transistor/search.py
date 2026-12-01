"""Six-rower Metropolis campaign. Invoke from the solver repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
os.environ["ROWERS_RECORD_EVENTS"] = "1"
os.environ.pop("ROWERS_TEST_R3_REFERENCE", None)
HERE = Path(__file__).resolve().parents[2] / "six_bead_campaign"
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rowerlib.simulation import Configuration, run_simulation
from rowerlib.eventlab.analysis import phase_knots, sample_phases
from .phase_circles import locate

ENGINE = Path("src/rowers_events").resolve()
FREE = [1, 2, 3, 5]
FIELDS = ["reference_x", "reference_y", "angles_deg"]
# Box per free centre, ordered as FREE. Bead 2 remains below bead 3.
LOW = np.array([[-21, -8], [-12, -32], [-10, -18], [5, -10]])
HIGH = np.array([[-3, 8], [12, -10], [10, -3], [24, 10]])
STEP_TIME = 40.0
HALF_CYCLES = 16
TEMP = 0.07
TRAIN = [710101, 710102]


def load(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def moments(delta):
    # First four Fourier moments of the response distribution on the circle.
    return np.array([np.exp(1j * n * delta).mean() for n in range(1, 5)])


class IncompletePhase(ValueError):
    pass


def paired(t, base, shifted, start, period):
    h = HALF_CYCLES * period

    def window(lo, hi):
        d = (shifted - base)[(t >= lo) & (t < hi)]
        if len(d) < 2 or not np.isfinite(d).all():
            raise IncompletePhase("Incomplete event-phase coverage in scoring window")
        return d

    # Subtract the pre-step offset in the matched pair. Let eight cycles pass
    # after the change before asking whether the output followed either sign.
    pre = window(start - h / 2, start)
    return moments(window(start + h / 2, start + h) - np.angle(np.exp(1j * pre).mean()))


def components(on, off):
    # Each row is one repeat, with columns for minus and plus, then harmonics.
    z = np.asarray(on).mean(axis=0)[:, 0]
    errors = 1 - (z * np.exp(-1j * np.radians([-45, 45]))).real
    # OFF can still oscillate. Penalise separation of the two sign distributions.
    diff = np.asarray(off).mean(axis=0)
    leak = float(np.mean(abs(diff[1] - diff[0]) ** 2) / 4)
    return dict(
        loss=float(max(errors) / (1 - np.cos(np.pi / 4)) + leak),
        minus=float(errors[0]),
        plus=float(errors[1]),
        off_leak=leak,
    )


def trace(cfg, seed, ratio, step, scratch):
    c = deepcopy(cfg)
    initial, control = c["drives"]
    period = initial["period"]
    end = STEP_TIME + (HALF_CYCLES + 3) * period
    drive = dict(initial, stop=STEP_TIME)
    pulse = dict(
        initial, start=STEP_TIME, stop=end, phase=initial["phase"] + np.radians(step)
    )
    c.update(
        seed=seed,
        total_time=end,
        drives=[
            drive,
            dict(control, stop=end, amplitude=ratio * initial["amplitude"]),
            pulse,
        ],
    )
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        raw = Path(tmp) / "raw"
        try:
            run_simulation(Configuration(c), str(ENGINE), raw)
            (events,) = raw.rglob("*.events.csv")
            t = np.arange(0, end - period, period / 24)
            t = t[t >= STEP_TIME - 10 * period]
            phase = sample_phases(phase_knots(events, c["num_beads"]), t)
        except Exception as exc:
            log = raw / "simulation.log"
            raise RuntimeError(
                log.read_text()[-2500:] if log.exists() else str(exc)
            ) from exc
    return t, phase[:, 5]


def assay(cfg, seed, scratch):
    out = []
    for gate in (0.5, 0):
        t, base = trace(cfg, seed, gate, 0, scratch)
        out.append(
            [
                paired(
                    t,
                    base,
                    trace(cfg, seed, gate, s, scratch)[1],
                    STEP_TIME,
                    cfg["drives"][0]["period"],
                )
                for s in (-45, 45)
            ]
        )
    return out


def measure(cfg, seed, scratch):
    try:
        return assay(cfg, seed, scratch)
    except IncompletePhase:
        return None


def aggregate(samples):
    valid = [s for s in samples if s is not None]
    # Worst possible valid score < 8. Missing output crossings must cost more.
    score = (
        components(*zip(*valid))
        if valid
        else dict(loss=0.0, minus=None, plus=None, off_leak=None)
    )
    score["invalid_repeats"] = len(samples) - len(valid)
    score["loss"] = (len(valid) * score["loss"] + 8 * score["invalid_repeats"]) / len(
        samples
    )
    return score


def evaluate(cfg, seeds, scratch):
    return aggregate([measure(cfg, seed, scratch) for seed in seeds])


def propose(cfg, rng):
    c = deepcopy(cfg)
    b = int(rng.choice(FREE))
    if rng.random() < 0.5:
        key = "angle"
        width = 45 if rng.random() < 0.15 else 12
        c["angles_deg"][b] = (
            c["angles_deg"][b] + rng.normal(0, width) + 180
        ) % 360 - 180
    else:
        key = "position"
        for field in FIELDS[:2]:
            c[field][b] += rng.normal(0, 1.2)
    xy = np.column_stack([c[f] for f in FIELDS[:2]])
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
    # Conservative orientation-independent clearance for nominal stroke envelopes.
    radius = (
        np.asarray(c["amplitude_per_bead"]) / 2
        + np.asarray(c["epsilon_per_bead"])
        + c["bead_radius"]
    )
    upper = np.triu_indices(6, 1)
    valid = (
        np.all(xy[FREE] >= LOW)
        and np.all(xy[FREE] <= HIGH)
        and xy[2, 1] < xy[3, 1]
        and np.all(distances[upper] > (radius[:, None] + radius[None, :])[upper])
    )
    return c, key, valid


def chain(idx, a, base, baseline):
    db = a.out / f"chain_{idx:02}.sqlite"
    rng = np.random.default_rng(819100 + idx)
    with sqlite3.connect(db) as con:
        con.execute(
            "create table if not exists steps(i integer primary key, state text, trial text)"
        )
        last = con.execute(
            "select i,state from steps order by i desc limit 1"
        ).fetchone()
        if last:
            i, raw = last
            cfg, score, best, bestscore, state = json.loads(raw)
            rng.bit_generator.state = state
        else:
            i = 0
            cfg, best, score, bestscore = base, base, baseline, baseline
        first = i
        while i < a.iterations:
            candidate, kind, valid = propose(cfg, rng)
            trial = evaluate(candidate, TRAIN, a.scratch) if valid else None
            accepted = valid and (
                trial["loss"] <= score["loss"]
                or np.log(max(rng.random(), 1e-300))
                < (score["loss"] - trial["loss"]) / TEMP
            )
            if accepted:
                cfg, score = candidate, trial
                if score["loss"] < bestscore["loss"]:
                    best, bestscore = cfg, score
            i += 1
            con.execute(
                "insert into steps values(?,?,?)",
                (
                    i,
                    json.dumps([cfg, score, best, bestscore, rng.bit_generator.state]),
                    json.dumps(
                        dict(
                            move=kind,
                            valid=bool(valid),
                            accepted=bool(accepted),
                            metrics=trial,
                        )
                    ),
                ),
            )
            con.commit()
            if i % 10 == 0 or i == a.iterations:
                print(
                    f"chain {idx:02} proposal {i} best {bestscore['loss']:.4f}",
                    flush=True,
                )

    return i - first


def signature():
    files = [
        ENGINE,
        *sorted(HERE.glob("*.py")),
        HERE / "start.json",
        HERE / "protocol.json",
        *sorted(Path("rowerlib").rglob("*.py")),
    ]
    return {
        str(
            p.relative_to(HERE)
            if HERE in p.parents
            else p.relative_to(Path.cwd())
            if p.is_absolute()
            else p
        ): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def search(a, base):
    stamp = dict(code=signature(), chains=a.chains)
    settings = a.out / "settings.json"
    if settings.exists() and load(settings) != stamp:
        raise ValueError("Campaign settings changed. Select a new --out directory.")
    write(settings, stamp)
    start = time.monotonic()
    path = a.out / "baseline.json"
    if not path.exists():
        write(path, evaluate(base, TRAIN, a.scratch))
    baseline = load(path)
    with ThreadPoolExecutor(a.workers) as pool:
        counts = list(pool.map(lambda i: chain(i, a, base, baseline), range(a.chains)))
    if sum(counts):
        print(
            f"Observed wall seconds per proposal across the whole pool: {(time.monotonic() - start) / sum(counts):.2f}",
            flush=True,
        )
    moves = []
    for i in range(a.chains):
        with sqlite3.connect(a.out / f"chain_{i:02}.sqlite") as db:
            moves.extend(
                json.loads(row[0]) for row in db.execute("select trial from steps")
            )
    frame = pd.DataFrame(moves)
    table = frame.groupby("move").agg(
        proposals=("valid", "size"),
        valid_fraction=("valid", "mean"),
        accepted_fraction=("accepted", "mean"),
    )
    table.to_csv(a.out / "proposal_summary.csv")
    print(table.to_string(), flush=True)
    print(f"Stage elapsed {(time.monotonic() - start) / 60:.2f} minutes", flush=True)


def distance(a, b):
    xy = [(np.array(a[f])[FREE] - np.array(b[f])[FREE]) / 2 for f in FIELDS[:2]]
    angles = (
        (np.array(a[FIELDS[2]])[FREE] - np.array(b[FIELDS[2]])[FREE] + 180) % 360 - 180
    ) / 20
    return np.sqrt(np.mean(np.square([*xy, angles])))


def export(name, cfg, out, repeats):
    base = out / "source" / name / "baseline"
    cells = []
    for cid, entry in load(HERE / "protocol.json").items():
        cells.append(entry["cell"])
        for mode, proto in entry["tasks"].items():
            for r in range(repeats):
                t = deepcopy(proto)
                c = dict(
                    cfg,
                    drives=t.pop("drives"),
                    total_time=t.pop("duration"),
                    seed=1923210000 + r,
                )
                t.update(configuration=c, id=f"{cid}_r{r:03}_{mode}", repeat=r)
                write(base / "tasks" / (t["id"] + ".json"), t)
    write(base / "plan.json", dict(cells=cells, runs=repeats))
    write(base / "score.json", dict(configuration=cfg))


def select(a, base):
    settings = load(a.out / "settings.json")
    if settings["code"] != signature():
        raise ValueError("Search implementation changed")
    pool_cfg = {"start_T": base}
    histories = []
    for i in range(settings["chains"]):
        name = f"chain_{i:02}"
        with sqlite3.connect(f"file:{a.out / name}.sqlite?mode=ro", uri=True) as db:
            rows = db.execute("select i,state,trial from steps order by i")
            last = None
            for n, state, trial in rows:
                last = json.loads(state)
                move = json.loads(trial)
                histories.append(
                    (
                        name,
                        n,
                        last[1]["loss"],
                        last[3]["loss"],
                        move["move"],
                        move["valid"],
                        move["accepted"],
                    )
                )
            if last is None:
                raise ValueError(f"Empty chain {name}")
            pool_cfg[name] = last[2]
    hist = pd.DataFrame(
        histories, columns="chain iteration loss best move valid accepted".split()
    )
    if hist.groupby("chain").iteration.max().nunique() != 1:
        raise ValueError("Search chains at different budgets")
    hist.to_csv(a.out / "search_history.csv", index=False)
    fig, ax = plt.subplots()
    for name, g in hist.groupby("chain"):
        ax.plot(g.iteration, g.best, alpha=0.4, lw=0.8)
    ax.axhline(load(a.out / "baseline.json")["loss"], ls=":", color="k")
    ax.set(xlabel="Metropolis proposal", ylabel="Best training loss")
    fig.tight_layout()
    fig.savefig(a.out / "search_progress.png")
    plt.close(fig)
    jobs = [
        (name, seed)
        for name in pool_cfg
        for seed in range(820000, 820000 + a.validation)
    ]

    def validation_job(job):
        name, seed = job
        cfg = pool_cfg[name]
        token = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        path = a.out / "validation_cache" / token / f"{seed}.json"
        if path.exists():
            value = load(path)
            return (
                None
                if value is None
                else np.array(value["real"]) + 1j * np.array(value["imag"])
            )
        v = measure(cfg, seed, a.scratch)
        arr = np.asarray(v)
        write(
            path,
            None if v is None else dict(real=arr.real.tolist(), imag=arr.imag.tolist()),
        )
        return v

    # Several chains can share their best geometry, including the starting T.
    unique = {}
    for job in jobs:
        unique.setdefault((json.dumps(pool_cfg[job[0]], sort_keys=True), job[1]), job)
    with ThreadPoolExecutor(a.workers) as pool:
        cached = dict(zip(unique, pool.map(validation_job, unique.values())))
    samples = [
        cached[(json.dumps(pool_cfg[n], sort_keys=True), seed)] for n, seed in jobs
    ]
    rows = []
    for name in pool_cfg:
        subset = [v for j, v in zip(jobs, samples) if j[0] == name]
        score = aggregate(subset)
        if len(subset) > 1:
            leave_one_out = np.array(
                [
                    aggregate(subset[:j] + subset[j + 1 :])["loss"]
                    for j in range(len(subset))
                ]
            )
            score["jackknife_se"] = float(
                leave_one_out.std(ddof=0) * np.sqrt(len(subset) - 1)
            )
        rows.append(dict(name=name, **score))
    ranked = pd.DataFrame(rows).sort_values("loss")
    names = ["start_T"]
    for name in ranked.name:
        if name != "start_T" and all(
            distance(pool_cfg[name], pool_cfg[n]) >= a.distinct for n in names
        ):
            names.append(name)
            if len(names) == a.finalists + 1:
                break
    ranked["selected"] = ranked.name.isin(names)
    ranked.to_csv(a.out / "validation.csv", index=False)
    # Isolate different selections / extended campaigns for cache integrity.
    design = {n: pool_cfg[n] for n in names}
    ident = hashlib.sha256(
        json.dumps([design, a.repeats], sort_keys=True).encode()
    ).hexdigest()[:12]
    report = a.out / ("report_" + ident)
    for name in names:
        export(name, pool_cfg[name], report, a.repeats)
    ranked.to_csv(report / "validation.csv", index=False)
    write(
        a.out / "selection.json",
        dict(names=names, report=report.name, repeats=a.repeats),
    )
    print(ranked.to_string(index=False))
    print("Selected:", names, flush=True)


def reports(a):
    sel = load(a.out / "selection.json")
    root = a.out / Path(sel["report"]).name
    shared = ["--source", str(root / "source"), "--names", *sel["names"]]

    def run(script, *args):
        subprocess.run([sys.executable, str(HERE / script), *args], check=True)

    physical = root / "characterisation"
    run(
        "characterise.py",
        "full",
        *shared,
        "--out",
        str(physical),
        "--workers",
        str(a.workers),
        "--repeats",
        str(sel["repeats"]),
    )
    run("phase_circles.py", *shared, "--out", str(physical))
    run(
        "messages.py",
        *shared,
        "--out",
        str(root / "messages"),
        "--results",
        str(physical),
        "--workers",
        str(a.workers),
        "--repeats",
        str(sel["repeats"]),
        "--cycles",
        "16",
    )
    for name in sel["names"]:
        folder = root / "messages" / name
        bits = (
            pd.read_csv(folder / "bits.csv").query("kind=='random' and bead==5").copy()
        )
        bits["error"] = 1 - bits.correct.astype(float)
        per = (
            bits.groupby(["gate", "bit_rate", "repeat", "sent"]).error.mean().unstack()
        )
        per["balanced"] = (per[0] + per[1]) / 2
        summary = per.groupby(level=[0, 1]).agg(["mean", "sem", "count"])
        summary.to_csv(folder / "message_map.csv")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
        for ax, col, title in zip(
            axes, [0, 1, "balanced"], ["Sent 0", "Sent 1", "Balanced"]
        ):
            g = summary[col]["mean"].reset_index()
            sc = ax.scatter(
                g.bit_rate, g.gate, c=g["mean"], vmin=0, vmax=1, s=240, cmap="viridis"
            )
            ax.set(title=title, xlabel="Bits per simulation time")
        axes[0].set_ylabel("Control / input")
        fig.colorbar(sc, ax=list(axes), label="Bit error fraction")
        fig.savefig(folder / "message_map.png", bbox_inches="tight")
        plt.close(fig)
    from .report import device_comparison

    device_comparison(
        root, root / "validation.csv", sel["names"], root / "device_comparison.png"
    )
    print("Reports ready:", root)


def benchmark(a):
    name = "g025_c05"
    cache = a.old_results / name / "cache"
    if a.replay_reference:
        cfg = load(HERE / "seven_reference.json")
        period = cfg["drives"][0]["period"]
        jobs = [(r, gate) for r in range(10) for gate in (0, 0.25, 0.5)]

        def replay(job):
            r, gate = job
            seed = cfg["seed"] + r
            t, baseline = trace(cfg, seed, gate, 0, a.scratch)
            return [
                paired(
                    t,
                    baseline,
                    trace(cfg, seed, gate, step, a.scratch)[1],
                    STEP_TIME,
                    period,
                )
                for step in (-45, 45)
            ]

        data = {gate: [] for gate in (0, 0.25, 0.5)}
        with ThreadPoolExecutor(a.workers) as pool:
            for (_, gate), values in zip(jobs, pool.map(replay, jobs)):
                data[gate].append(values)
    else:
        base = a.old_source / name / "baseline"
        plan = load(base / "plan.json")
        (cell,) = [c for c in plan["cells"] if np.isclose(np.degrees(c["value"]), -60)]
        period = load(base / "tasks" / (cell["id"] + "_r000_high_base.json"))[
            "configuration"
        ]["drives"][0]["period"]
        data = {r: [] for r in (0, 0.25, 0.5)}
        for r in range(plan["runs"]):
            for gate, values in data.items():

                def get(step):
                    path = locate(
                        cache,
                        base,
                        cell["id"],
                        r,
                        -60,
                        2 * gate,
                        step,
                        cell["protocol"]["fractions"],
                    )
                    with np.load(path) as z:
                        return z["time"], z["phase"][:, 5]

                t, ref = get(0)
                signs = []
                for s in (-45, 45):
                    u, shift = get(s)
                    if not np.array_equal(t, u):
                        raise ValueError("Unmatched phase grids")
                    signs.append(
                        paired(t, ref, shift, cell["protocol"]["phase"]["time"], period)
                    )
                values.append(signs)
    rows = []
    for gate in (0.25, 0.5):
        for label, subset in (
            ("all", slice(None)),
            ("even", slice(None, None, 2)),
            ("odd", slice(1, None, 2)),
        ):
            rows.append(
                dict(
                    gate=gate,
                    subset=label,
                    **components(data[gate][subset], data[0][subset]),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(a.out / "seven_bead_benchmark.csv", index=False)
    print(df.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["benchmark", "search", "select", "reports"])
    p.add_argument("--out", type=Path, default=Path("results/six_bead_T"))
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--chains", type=int, default=48)
    p.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="Total proposals per chain, including previously completed proposals",
    )
    p.add_argument("--validation", type=int, default=10)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--finalists", type=int, default=3)
    p.add_argument("--distinct", type=float, default=0.5)
    p.add_argument(
        "--scratch",
        type=Path,
        help="Existing node-local temp directory, default uses system temp",
    )
    p.add_argument(
        "--old-results", type=Path, default=Path("results/transistor_characterisation")
    )
    p.add_argument("--old-source", type=Path)
    p.add_argument(
        "--replay-reference",
        action="store_true",
        help="Regenerate 90 short seven-bead reference trajectories when archives are unavailable",
    )
    a = p.parse_args()
    if (
        min(a.workers, a.chains, a.iterations, a.validation, a.repeats, a.finalists) < 1
        or a.repeats > 10
    ):
        p.error("Positive budgets required and report repeats must be 1–10")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = load(HERE / "start.json")
        Configuration(cfg).validate()
        if a.stage == "benchmark":
            rid = "shortlist_validation_20261119_105039_ErsVHy"
            if a.old_source is None:
                a.old_source = next(
                    (
                        p / rid
                        for p in [
                            Path("results/eventlab_20261110_204511"),
                            Path("rower_characterisation"),
                        ]
                        if (p / rid / "g025_c05/baseline/plan.json").exists()
                    ),
                    None,
                )
            if a.old_source is None and not a.replay_reference:
                p.error(
                    "Give --old-source pointing to the seven-bead validation directory"
                )
            benchmark(a)
        elif a.stage == "search":
            search(a, cfg)
        elif a.stage == "select":
            select(a, cfg)
        else:
            reports(a)


if __name__ == "__main__":
    main()
