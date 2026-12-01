#!/usr/bin/env python3
"""Plot saved Metropolis reference positions; no simulations or project imports.

Usage:
  python plot_metropolis_geometry.py --search results/transistor_device_7/search_fast
Requires numpy and matplotlib. Saves PNG/PDF figures and coordinates.csv in
SEARCH/geometry_plots (or --out). Iteration zero is the initial evaluated state.
Rejected proposals leave the chain at its previous geometry. Tracks represent
optimisation steps, NOT bead motion in physical time. Only history through the
first occurrence of the saved best is plotted by default; use --full-history to
include subsequent exploration. Geometry arrays must be explicit reference_x/y.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize


def configuration(record):
    if 'configuration' in record:
        return record['configuration']
    if 'best' in record:
        return configuration(record['best'])
    return record


def positions(record):
    c = configuration(record)
    xy = np.column_stack((c.get('reference_x', []), c.get('reference_y', []))).astype(float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or not np.isfinite(xy).all():
        raise ValueError('Expected finite, explicit reference_x and reference_y arrays in each configuration.')
    return xy


def score_label(record):
    score = record.get('score')
    return '' if score is None else '\nscore = {:.4f}'.format(score)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--search', type=Path, required=True, help='Folder containing history.json and best.json')
    p.add_argument('--out', type=Path, help='Default: SEARCH/geometry_plots')
    p.add_argument('--full-history', action='store_true', help='Include exploration after the saved best was first reached')
    args = p.parse_args()
    history = json.loads((args.search / 'history.json').read_text())
    if history.get('method', 'metropolis') != 'metropolis':
        raise ValueError('This script expects Metropolis history.')
    records = history['history']
    if not records:
        raise ValueError('history.json has no states.')
    best_path = args.search / 'best.json'
    best = json.loads(best_path.read_text()) if best_path.exists() else history['best']
    if 'best' in best and 'configuration' not in best:
        best = best['best']
    all_xy = np.stack([positions(r) for r in records])
    best_xy = positions(best)
    if best_xy.shape != all_xy.shape[1:]:
        raise ValueError('Best and history have different bead counts.')
    # Match the complete configuration, not just the positions: other parameters
    # may have been varied in some searches. Evaluation ID is preferred.
    matches = [i for i, r in enumerate(records)
               if (best.get('evaluation_id') is not None and r.get('evaluation_id') == best['evaluation_id'])
               or configuration(r) == configuration(best)]
    if not matches:
        raise ValueError('Saved best was not found in history. Check these files belong to the same run.')
    best_step = matches[0]
    stop = len(records) - 1 if args.full_history else best_step
    xy = all_xy[:stop + 1]
    nbeads = xy.shape[1]
    out = args.out or args.search / 'geometry_plots'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    colours = plt.get_cmap('tab10')(np.arange(nbeads) % 10)
    extent = np.concatenate((xy.reshape(-1, 2), best_xy))
    lo, hi = extent.min(axis=0), extent.max(axis=0)
    span = max(float(np.max(hi - lo)), 1.)
    pad = 0.12 * span

    def setup(ax):
        ax.set(xlabel='Reference x (simulation length units)', ylabel='Reference y (simulation length units)',
               xlim=(lo[0]-pad, hi[0]+pad), ylim=(lo[1]-pad, hi[1]+pad))
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.2)

    def beads(ax, coords):
        ax.scatter(coords[:, 0], coords[:, 1], c=colours, s=180, edgecolor='black', zorder=4)
        for b, (x, y) in enumerate(coords):
            ax.annotate(str(b), (x, y), ha='center', va='center', color='white', weight='bold', zorder=5)

    def save(fig, name):
        for ext in ('png', 'pdf'):
            fig.savefig(out / (name + '.' + ext), dpi=220, bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    for ax, coords, title in zip(axes, [xy[0], best_xy],
            ['Initial geometry: iteration 0' + score_label(records[0]),
             'Best geometry: iteration {}'.format(best_step) + score_label(best)]):
        setup(ax)
        beads(ax, coords)
        ax.set_title(title)
    fig.suptitle('Metropolis geometry: bead labels are zero-based IDs; identical spatial scales')
    save(fig, 'initial_vs_best')

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    norm = Normalize(0, max(stop, 1))
    for b in range(nbeads):
        path = xy[:, b, :]
        axes[0].plot(path[:, 0], path[:, 1], color=colours[b], lw=1.5, alpha=.8, label='Bead {}'.format(b))
        if len(path) > 1:
            segments = np.stack((path[:-1], path[1:]), axis=1)
            lc = LineCollection(segments, cmap='viridis', norm=norm, linewidths=1.6)
            lc.set_array(np.arange(1, len(path)))
            axes[1].add_collection(lc)
        axes[1].scatter(path[:, 0], path[:, 1], c=np.arange(len(path)), cmap='viridis', norm=norm, s=8)
    for ax in axes:
        setup(ax)
        ax.scatter(xy[0, :, 0], xy[0, :, 1], s=120, facecolors='none', edgecolors='black', zorder=5, label='Initial (circle)')
        ax.scatter(best_xy[:, 0], best_xy[:, 1], marker='*', s=180, color='black', zorder=6, label='Best (star)')
        for b, point in enumerate(best_xy):
            ax.annotate(str(b), point, xytext=(7, 7), textcoords='offset points', weight='bold')
    axes[0].set_title('Paths coloured by bead')
    axes[0].legend(fontsize=8, loc='best', ncol=2)
    axes[1].set_title('Paths coloured by Metropolis iteration')
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=axes[1], label='Iteration n')
    fig.suptitle('Reference-position paths, iterations 0–{} (not physical motion)'.format(stop))
    save(fig, 'geometry_tracks')

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for b in range(nbeads):
        for d, ax in enumerate(axes):
            ax.plot(np.arange(len(xy)), xy[:, b, d], color=colours[b], label='Bead {}'.format(b), lw=1.3)
    for d, ax in enumerate(axes):
        ax.set_ylabel('Reference {} (length units)'.format('xy'[d]))
        ax.axvline(best_step, color='black', ls=':', label='Best iteration')
        ax.grid(alpha=.2)
    axes[0].legend(ncol=4, fontsize=9)
    axes[1].set_xlabel('Metropolis iteration n')
    fig.suptitle('Bead coordinates across optimisation; rejected steps retain the current state')
    save(fig, 'coordinates_vs_iteration')
    with (out / 'coordinates.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['iteration', 'bead', 'reference_x', 'reference_y', 'score', 'accepted'])
        for i, state in enumerate(xy):
            for b, point in enumerate(state):
                writer.writerow([i, b, *point, records[i].get('score'), records[i].get('accepted')])
    print('Best first reached at iteration {}; plotted iterations 0–{}.'.format(best_step, stop))
    print('Saved three figures (PNG + PDF) and coordinates.csv to: {}'.format(out.resolve()))


if __name__ == '__main__':
    main()
