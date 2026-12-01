#!/usr/bin/env python3
"""Thermal temperature versus control-force map. Run from the project root.
Reuses rowerlib's trajectory execution, measurements and reporting unchanged.
Default temperature grid includes zero and the saved temperature. Values are
simulation temperature units, NOT calibrated kelvin. --temperatures overrides it.
No optimisation or geometry change. Resume requires identical scientific settings.
"""
import argparse
import os
from pathlib import Path
from copy import deepcopy

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from rowerlib.experiments import transistor_maps as maps
from rowerlib.simulation import load_configuration, fingerprint
from rowerlib.objectives.device import check_source, stationary_config
from rowerlib.experiments.switch_cycles import refine_timestep
import numpy as np


def build_plan(base, protocol, temperatures, controls, runs, seed, divisor):
    check_source(base, protocol)
    base = refine_timestep(base, divisor)
    jobs, cells = {}, []
    for iy, force in enumerate(controls):
        for ix, temperature in enumerate(temperatures):
            cfg = base.updated(temperature=float(temperature))
            check_source(cfg, protocol)
            refs = []
            for repeat in range(runs):
                pair = {}
                for role, control, on in (('driven', force, True), ('off', 0., True),
                                         ('control_only', force, False), ('neither', 0., False)):
                    current = stationary_config(cfg.updated(seed=seed+repeat), protocol, control, on)
                    if control == 0:
                        current = current.updated(**{'drives[1].phase': 0.})
                    key = maps.digest(current.values)
                    jobs.setdefault(key, {'id': key, 'configuration': current.values})
                    pair[role] = key
                refs.append(pair)
            cells.append({'ix': ix, 'iy': iy, 'x': float(temperature), 'temperature': float(temperature),
                          'control_amplitude': float(force),
                          'input_amplitude': cfg.values['drives'][0]['amplitude'],
                          'input_frequency': 1/cfg.values['drives'][0]['period'],
                          'control_frequency': 1/cfg.values['drives'][1]['period'], 'repeats': refs})
    return {'version': 1, 'runs': runs, 'seed': seed, 'dt_divisor': divisor,
            'base_configuration': base.values, 'protocol': protocol,
            'settings': {'temperatures': temperatures, 'control_amplitudes': controls},
            'maps': {'noise': {'x': temperatures, 'y': controls,
                              'xlabel': 'Temperature (simulation units)', 'cells': cells}}, 'jobs': jobs}


def report(plan, records, out):
    summary = maps.report(plan, records, out)
    # Supplement the existing slip-count plots with rates over the fixed window.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    duration = float(np.diff(plan['protocol']['stationary']['window'])[0])
    m = summary['noise']
    for bead in map(str, maps.Configuration(plan['base_configuration']).targets('output')):
        grid = np.full((len(m['y']), len(m['x'])), np.nan)
        for cell in m['cells']:
            if cell['complete']:
                count = cell['outputs'][bead]['slips']['mean']
                if count is not None:
                    grid[cell['iy'], cell['ix']] = count / duration
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('lightgrey')
        im = ax.pcolormesh(m['x'], m['y'], grid, shading='nearest', cmap=cmap)
        ax.set(xlabel=m['xlabel'], ylabel='Control force amplitude',
               title=f'Output {bead}: mean phase-slip rate',
               xlim=(min(m['x']), max(m['x'])), ylim=(min(m['y']), max(m['y'])))
        fig.colorbar(im, ax=ax, label='Slips / simulation time unit')
        fig.savefig(Path(out)/f'noise_output_{bead}_slip_rate.png', dpi=180)
        plt.close(fig)
    with (Path(out)/'README.md').open('a') as stream:
        stream.write('\nNoise map: x and CSV x are absolute simulation temperature, not noise amplitude or kelvin.\n'
                     'Geometry, drives, duration and timestep are fixed across the grid. All four cases use the same temperature.\n'
                     'Thermal displacement amplitude scales with sqrt(temperature). Zero temperature retains random initial conditions.\n'
                     'Slip rate divides mean slip count by the configured observation-window duration.\n'
                     'A coarse noise scan is not a timestep-convergence test; validate selected noisy points at finer dt.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('results/transistor_device_7/search_fast/best.json'))
    p.add_argument('--out', type=Path, default=Path('results/transistor_device_7/noise_map'))
    p.add_argument('--exe', type=Path, default=Path('src/rowers'))
    p.add_argument('--temperatures', type=float, nargs='+')
    p.add_argument('--controls', type=float, nargs='+', default=[0., .3, .6, .75, .9, 1.05, 1.2, 1.35, 1.5])
    p.add_argument('--runs', type=int, default=10)
    p.add_argument('--cores', type=int, default=4)
    p.add_argument('--seed', type=int, default=745250000)
    p.add_argument('--dt-divisor', type=int, default=2)
    for flag in ('smoke', 'plan-only', 'resume', 'report-only', 'keep'):
        p.add_argument('--'+flag, action='store_true')
    a = p.parse_args()
    if a.report_only:
        if a.resume or a.plan_only: p.error('Report-only cannot combine with resume or plan-only')
        saved = maps.read(a.out/'plan.json')['plan']
        with maps.output_lock(a.out): report(saved, maps.completed_records(a.out, saved), a.out/'reports')
        return
    if min(a.runs, a.cores, a.dt_divisor) < 1 or not 0 <= a.seed < a.seed+a.runs <= 2**32:
        p.error('Invalid runs, cores, divisor or seeds')
    record = maps.read(a.config); record = record.get('best', record)
    base = load_configuration(a.config)
    protocol = record.get('protocol', {}).get('device')
    if protocol is None: p.error('Configuration must contain the saved device protocol')
    t0 = float(base.values['temperature'])
    # Linear spacing makes the first map easy to read. If T0=0, 0..0.1 is
    # only an exploratory range; adjust after observing the results.
    temps = a.temperatures if a.temperatures is not None else sorted(set([0., t0] +
                [float(t) for t in np.linspace(0., 4*t0 if t0 > 0 else .1, 9)]))
    controls = a.controls
    for label, values in [('temperatures', temps), ('controls', controls)]:
        if len(values) < 2 or not np.all(np.isfinite(values)) or min(values) < 0 or np.any(np.diff(values) <= 0):
            p.error(label+' must contain at least two finite nonnegative strictly increasing values')
    if controls[0] != 0: p.error('Controls must start at zero')
    if a.smoke:
        a.runs = 1
        temps = [temps[i] for i in sorted({0, len(temps)//2, len(temps)-1})]
        controls = [controls[i] for i in sorted({0, len(controls)//2, len(controls)-1})]
    train_runs = record.get('protocol', {}).get('runs', 0)
    if base.values['seed'] >= 0:
        train_seeds = {(base.values['seed']+i) % 2**32 for i in range(train_runs)}
        if train_seeds.intersection(range(a.seed, a.seed+a.runs)): p.error('Seeds overlap training')
    plan = build_plan(base, protocol, temps, controls, a.runs, a.seed, a.dt_divisor)
    print(f'Saved temperature: {t0}; map temperatures: {temps}', flush=True)
    print(f'Grid cells: {len(temps)*len(controls)}; unique trajectories: {len(plan["jobs"])}; repeats: {a.runs}', flush=True)
    if a.plan_only: return
    if not a.exe.is_file(): p.error('Missing simulator executable')
    # Hash all Python analysis sources so changed code cannot silently enter a resumed map.
    root = Path(maps.__file__).resolve().parents[1]
    signature = {'plan': maps.digest(plan), 'exe': fingerprint(a.exe), 'keep': a.keep,
                 'runner': fingerprint(__file__),
                 'code': {str(f.relative_to(root)): fingerprint(f) for f in sorted(root.rglob('*.py'))}}
    if not a.resume: a.out.mkdir(parents=True, exist_ok=False)
    with maps.output_lock(a.out):
        if a.resume:
            if maps.read(a.out/'plan.json')['signature'] != signature:
                raise ValueError('Resume settings/code/executable differ; use original settings or a new output directory.')
        else:
            maps.atomic(a.out/'plan.json', {'signature': signature, 'plan': plan,
                        'source': str(a.config.resolve()), 'source_sha256': fingerprint(a.config)})
        records = maps.execute(plan, a.out.resolve(), a.exe.resolve(), a.cores, a.keep)
        report(plan, records, a.out/'reports')
        errors = sum(r['status'] != 'ok' for r in records.values())
        print(f'Finished. Reports: {a.out.resolve()}/reports; failed trajectories: {errors}', flush=True)
        if errors: raise SystemExit('Inspect failed jobs; --resume retries missing/failed trajectories.')


if __name__ == '__main__':
    main()
