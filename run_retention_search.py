#!/usr/bin/env python3
"""Prepare, benchmark and launch independent retention Metropolis chains."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os
from rowerlib.simulation import load_configuration, ParameterSpace, save_json
from rowerlib.experiments.switch_cycles import refine_timestep
from rowerlib.objectives.device import check_source
from rowerlib.objectives.retention import validate_retention

ROOT=Path(__file__).resolve().parent
DEFAULT_VALIDATION='results/transistor_refine_20261029_102142_002115/validation_winner/settings.json'


def prepare(a):
    settings_path=a.validation.resolve()
    settings=json.loads(settings_path.read_text())
    source=Path(settings['source'])
    if not source.is_absolute():source=ROOT/source
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if settings.get('source_sha256') and digest!=settings['source_sha256']:
        raise ValueError('Validated source checkpoint changed; refusing to use it')
    history=json.loads((source.parent/'history.json').read_text())
    spec=history['free_parameters']
    if not spec or any(not k.startswith(('reference_x[','reference_y[')) for k in spec):
        raise ValueError('Expected the geometry-only refinement search specification')
    base=load_configuration(source)
    # Exactly once, relative to the validated source checkpoint (not its dt2 output).
    base=refine_timestep(base,a.dt_divisor).updated(seed=a.seed)
    protocol=settings['protocol']
    check_source(base,protocol);ParameterSpace(base,spec)
    retention=json.loads((ROOT/'templates/computing/transistor_retention.json').read_text())
    validate_retention(retention,protocol)
    a.work.mkdir(parents=True,exist_ok=False)
    save_json(a.work/'start.json',{'configuration':base.values})
    save_json(a.work/'device.json',protocol)
    save_json(a.work/'search.json',spec)
    save_json(a.work/'fast.json',json.loads((ROOT/'templates/computing/transistor_fast.json').read_text()))
    save_json(a.work/'retention.json',retention)
    save_json(a.work/'preparation.json',dict(source=str(source),source_sha256=digest,
        validation_settings=str(settings_path),dt_divisor=a.dt_divisor,dt=base.values['dt'],
        seed=a.seed,created_utc=datetime.now(timezone.utc).isoformat()))
    print(f'Prepared: {a.work}\nSource: {source}\nTraining dt: {base.values["dt"]}\n'
          'Same geometry bounds and proposal steps as the refinement; all drive settings preserved.\n'
          'Training: 7 stationary simulations + 1 switching trajectory per repeat.')


def command(a,folder,iterations,proposal_seed):
    seed=json.loads((a.work/'preparation.json').read_text())['seed']
    return [sys.executable,'-u',str(ROOT/'rowers.py'),'optimise','--objective','retention',
        '--work',str(folder),'--config',str(a.work/'start.json'),'--protocol',str(a.work/'device.json'),
        '--search-spec',str(a.work/'search.json'),'--fast-spec',str(a.work/'fast.json'),
        '--retention-spec',str(a.work/'retention.json'),'--out',str(folder/'search'),
        '--iterations',str(iterations),'--runs',str(a.runs),'--cores',str(a.cores_per_search),
        '--seed',str(seed),'--proposal-seed',str(proposal_seed),'--search-temperature',str(a.search_temperature)]


def run(a):
    env=os.environ.copy()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
    if a.stage in ('benchmark','pilot'):
        folder=a.work/a.stage;folder.mkdir(exist_ok=False)
        cmd=command(a,folder,0 if a.stage=='benchmark' else 5,701)
        with (a.work/f'{a.stage}.log').open('x') as log:
            process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env,cwd=ROOT)
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            if process.wait():raise SystemExit(f'{a.stage} failed; see {log.name}')
        return
    # Preflight all outputs before starting any expensive jobs.
    folders=[a.work/f'chain_{i+1}' for i in range(a.searches)]
    if any(p.exists() or (a.work/f'{p.name}.log').exists() for p in folders):
        raise ValueError('Search outputs exist; choose a new prepared work folder. This is not a resume command.')
    workers=a.searches*min(a.runs,a.cores_per_search)
    print(f'Launching {a.searches} chains, up to {workers} simulation workers in total.',flush=True)
    jobs=[]
    try:
        for i,folder in enumerate(folders):
            folder.mkdir()
            log=(a.work/f'{folder.name}.log').open('x')
            process=subprocess.Popen(command(a,folder,a.iterations,701+101*i),stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
            jobs.append((process,log,folder))
            print(f'{folder.name}: PID {process.pid}; log {log.name}',flush=True)
        failures=[]
        for process,log,folder in jobs:
            if process.wait():failures.append(folder.name)
            log.close()
        if failures:raise RuntimeError('Failed chains: '+', '.join(failures))
    except BaseException:
        for process,log,_ in jobs:
            if process.poll() is None:process.terminate()
            log.close()
        raise
    records=[]
    for folder in folders:
        best=folder/'search/best.json';r=json.loads(best.read_text())
        records.append(dict(checkpoint=str(best),score=r['score'],fast_score=r['fast_score'],retention=r['retention']))
    records.sort(key=lambda r:r['score'],reverse=True)
    save_json(a.work/'ranking.json',records)
    print(json.dumps(records,indent=2))
    print('Training ranking only. Validate finalists on fresh seeds before choosing a winner.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','benchmark','pilot','search','status'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--validation',type=Path,default=ROOT/DEFAULT_VALIDATION)
    p.add_argument('--dt-divisor',type=int,default=2,help='prepare only; relative to validated source checkpoint')
    p.add_argument('--seed',type=int,default=1252500000,help='prepare only; common simulator seeds across chains')
    p.add_argument('--runs',type=int,default=5)
    p.add_argument('--cores-per-search',type=int,default=5)
    p.add_argument('--searches',type=int,default=6)
    p.add_argument('--iterations',type=int,default=300)
    p.add_argument('--search-temperature',type=float,default=.05)
    a=p.parse_args();a.work=a.work.resolve()
    if min(a.runs,a.cores_per_search,a.searches,a.dt_divisor)<1 or a.iterations<0 or not 0<=a.seed<2**32 or a.seed+a.runs>2**32 or not a.search_temperature>0:
        p.error('Invalid numerical setting')
    if a.stage=='prepare':prepare(a)
    elif a.stage=='status':
        for file in sorted(a.work.glob('*.log')):
            print('\n'+str(file))
            print('\n'.join(file.read_text(errors='replace').splitlines()[-4:]))
    else:run(a)

if __name__=='__main__':main()
