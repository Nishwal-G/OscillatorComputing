"""Figures that can be measured again from the published numerical tables."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from .followup import plot_grid, plot_heat
from .operating_map import output_bits, summarise


def device_comparison(root, validation, names, target):
    ranked = pd.read_csv(validation).set_index("name").loc[names]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(
        ranked.index, ranked.loss, yerr=ranked.get("jackknife_se"), color="steelblue"
    )
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set(ylabel="Held-out loss", title="Paired step assay")
    for name in names:
        g = pd.read_csv(root / "messages" / name / "bits.csv").query(
            "kind=='random' and bead==5"
        )
        for gate, style in [(0, ":"), (0.5, "-")]:
            v = g[g.gate == gate].groupby(["bit_rate", "repeat"]).correct.mean()
            err = (1 - v).groupby(level=0).agg(["mean", "sem"])
            axes[1].errorbar(
                err.index,
                err["mean"],
                yerr=err["sem"].fillna(0),
                fmt="o",
                linestyle=style,
                label=f"{name} · {gate:g}",
            )
    axes[1].set(
        xlabel="Bits per simulation time",
        ylabel="Bit error fraction",
        title="Independent random words",
    )
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(target, dpi=170)
    plt.close(fig)


def branch_coordinates(frame):
    """Measure reference-centre geometry with the downward vertical as zero."""
    dx = frame.x2 - frame.x3
    down = frame.y3 - frame.y2
    tilt = np.degrees(np.arctan2(dx, down))
    upper = np.degrees(np.arctan2(frame.x3, -frame.y3))
    # A positive bend turns right as we walk from the junction through 3 to 2.
    return frame.assign(
        tilt=tilt, bend=(tilt - upper + 180) % 360 - 180, distance=np.hypot(dx, down)
    )


def chain_differences(data):
    rows = []
    for chain, group in data.groupby("chain"):
        top = group.loc[group.top10]
        other = group.loc[~group.top10]
        record = dict(chain=chain, n_top=len(top), n_other=len(other))
        for metric in ("tilt", "bend", "distance"):
            label = metric if metric == "distance" else metric + "_deg"
            a, b = top[metric].median(), other[metric].median()
            record.update(
                {f"top_{label}": a, f"other_{label}": b, f"diff_{label}": a - b}
            )
        rows.append(record)
    return pd.DataFrame(rows)


def branch_plots(data, names, history, out):
    differences = chain_differences(data)
    differences.to_csv(out / "branch_tilt_by_chain.csv", index=False)
    ordered = differences.query("n_top >= 10 and n_other >= 10").sort_values(
        "diff_tilt_deg"
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    finalists = [int(name.split("_")[1]) for name in names]
    colors = dict(zip(finalists, ["tab:blue", "tab:orange", "tab:green"]))
    for ax, metric in zip(axes, ("tilt", "bend")):
        ax.scatter(
            range(len(ordered)),
            ordered[f"diff_{metric}_deg"],
            c=[colors.get(c, "0.5") for c in ordered.chain],
        )
        ax.axhline(0, color="black", lw=0.8)
        ax.set(
            xticks=range(len(ordered)),
            xticklabels=ordered.chain,
            xlabel="Chain (ordered by tilt difference)",
            ylabel="Median difference (degrees)",
            title=metric.capitalize(),
        )
        ax.tick_params(axis="x", rotation=90, labelsize=7)
    fig.savefig(out / "branch_tilt_across_chains.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(
        2, len(names), squeeze=False, figsize=(13, 6), layout="constrained"
    )
    endpoints = []
    for col, chain in enumerate(finalists):
        steps = (
            history[history.chain == f"chain_{chain:02d}"]
            .set_index("iteration")
            .sort_index()
        )
        best_at = steps.best.idxmin()
        accepted = data[(data.chain == chain) & data.accepted].set_index("iteration")
        # Rejected moves leave the physical layout at its last accepted state.
        start = pd.DataFrame(
            {"tilt": [0.0], "bend": [0.0], "distance": [12.0]}, index=[0]
        )
        trace = pd.concat([start, accepted[["tilt", "bend", "distance"]]])
        trace = trace.reindex(range(steps.index.max() + 1)).ffill()
        endpoints.append(trace.loc[best_at])
        for ax, metric in zip(axes[:, col], ("tilt", "bend")):
            ax.step(trace.index, trace[metric], where="post", lw=1, color=colors[chain])
            ax.axvline(best_at, ls=":", color=".4")
            ax.plot(best_at, trace.loc[best_at, metric], "ko", ms=5)
            ax.set(xlabel="Proposal", ylabel=f"{metric.capitalize()} (degrees)")
        axes[0, col].set_title(f"chain_{chain:02d} at proposal {best_at}")
    fig.savefig(out / "branch_tilt_paths.png", dpi=160)
    plt.close(fig)

    bins = [np.arange(-90, 101, 10), np.arange(0, 30, 2)]
    counts = np.histogram2d(data.tilt, data.distance, bins=bins)[0]
    top = data[data.top10]
    hits = np.histogram2d(top.tilt, top.distance, bins=bins)[0]
    fraction = np.divide(
        hits, counts, out=np.full_like(hits, np.nan), where=counts >= 10
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, values, options, label in [
        (axes[0], counts, {}, "Scored proposals"),
        (
            axes[1],
            fraction,
            {
                "cmap": "RdBu_r",
                "norm": TwoSlopeNorm(
                    vcenter=0.1,
                    vmin=0,
                    vmax=max(
                        0.11, np.max(fraction, where=np.isfinite(fraction), initial=0)
                    ),
                ),
            },
            "Fraction in top decile",
        ),
    ]:
        mesh = ax.pcolormesh(*bins, values.T, **options)
        fig.colorbar(mesh, ax=ax, label=label)
        ax.plot(0, 12, "kx", ms=8, label="Starting T")
        for chain, point in zip(finalists, endpoints):
            ax.scatter(
                point.tilt,
                point.distance,
                color=colors[chain],
                edgecolor="black",
                label=f"chain_{chain:02d}",
            )
        ax.set(
            xlabel="Tilt from downward vertical (degrees)", ylabel="Bead 2–3 separation"
        )
    axes[0].legend(fontsize=8)
    fig.savefig(out / "branch_tilt_distance.png", dpi=160)
    plt.close(fig)


def figures(reference, out):
    selection = json.loads((reference / "selection.json").read_text())
    report = reference / Path(selection["report"]).name
    names = selection["names"]
    finalists = [name for name in names if name != "start_T"]
    out.mkdir(parents=True, exist_ok=True)
    device_comparison(
        report, reference / "validation.csv", names, out / "device_comparison.png"
    )
    tables = []
    for name in names:
        bits = output_bits(pd.read_csv(report / "messages" / name / "bits.csv"))
        frame = summarise(bits, name)
        tables.append(frame)
    pd.concat(tables, ignore_index=True).to_csv(
        out / "archived_message_cells.csv", index=False
    )
    refined = reference / "six_bead_dec01"
    cells = pd.read_csv(refined / "message_cells.csv")
    plot_grid([cells[cells.geometry == n] for n in finalists], out)
    proposals = branch_coordinates(pd.read_csv(refined / "scored_proposals.csv"))
    plot_heat(proposals, out)
    branch_plots(
        proposals, finalists, pd.read_csv(reference / "search_history.csv"), out
    )
    print(out)


def geometry_paths(run, names, history, out):
    """Follow the accepted centres to each finalist using the full chain records."""
    import sqlite3
    from .search import FIELDS, FREE, HERE

    start = json.loads((HERE / "start.json").read_text())
    fig, axes = plt.subplots(
        1,
        len(names),
        squeeze=False,
        figsize=(5 * len(names), 5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, name in zip(axes.flat, names):
        steps = history[history.chain == name].set_index("iteration")
        last = int(steps.best.idxmin())
        # If the initial geometry wins, its coordinates already describe the path.
        configs = [start]
        uri = (run / (name + ".sqlite")).resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            for state, trial in db.execute(
                "SELECT state, trial FROM steps WHERE i <= ? ORDER BY i", (last,)
            ):
                if json.loads(trial)["accepted"]:
                    configs.append(json.loads(state)[0])
        for bead, color in zip(FREE, ("tab:blue", "tab:orange", "seagreen", "purple")):
            x = [cfg[FIELDS[0]][bead] for cfg in configs]
            y = [cfg[FIELDS[1]][bead] for cfg in configs]
            angle = np.radians(configs[-1][FIELDS[2]][bead])
            end = 0.5 * configs[-1]["amplitude_per_bead"][bead] * np.array([-1.0, 1.0])
            ax.plot(x, y, lw=0.8, color=color, alpha=0.55)
            ax.scatter(x[0], y[0], edgecolor=color, facecolor="white")
            ax.plot(
                x[-1] + end * np.cos(angle),
                y[-1] + end * np.sin(angle),
                color=color,
                lw=3,
            )
            ax.annotate(
                str(bead),
                (x[-1], y[-1]),
                xytext=(3, 4),
                textcoords="offset points",
                color=color,
            )
        ax.scatter([-24, 0], [0, 0], marker="s", color="black")
        ax.set(title=f"{name} at proposal {last}", xlabel="Reference x", aspect="equal")
    axes[0, 0].set_ylabel("Reference y")
    fig.savefig(out / "metropolis_geometry_paths.png", dpi=170)
    plt.close(fig)
