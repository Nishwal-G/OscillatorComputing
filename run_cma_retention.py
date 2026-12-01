#!/usr/bin/env python3
"""Run CMA-ES from the retention Metropolis winner using its unchanged protocol."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('plan','search','resume','status'))
    p.add_argument('--work', type=Path, required=True, help='Existing retention search root')
    p.add_argument('--config', type=Path, help='Override ranking.json winner explicitly')
    p.add_argument('--out', type=Path, help='Default WORK/cmaes_retention')
    p.add_argument('--evaluations', type=int, default=300, help='New candidates, plus one baseline')
    p.add_argument('--population', type=int, default=12)
    p.add_argument('--runs', type=int, default=5)
    p.add_argument('--cores', type=int, default=30, help='TOTAL simulation-worker limit')
    p.add_argument('--sigma', type=float, default=1.0)
    p.add_argument('--proposal-seed', type=int, default=20261105)
    a = p.parse_args()
    work = a.work.resolve()
    out = (a.out or work/'cmaes_retention').resolve()
    if a.stage=='status':
        path=out/'status.json'
        print(path.read_text() if path.is_file() else 'No completed evaluation yet.')
        return
    source = a.config
    if source is None:
        ranking=json.loads((work/'ranking.json').read_text())
        source=Path(ranking[0]['checkpoint'])
    if not source.is_absolute(): source=ROOT/source
    source=source.resolve()
    required=[source, *(work/(k+'.json') for k in ('search','device','fast','retention','preparation'))]
    for path in required:
        if not path.is_file(): raise SystemExit('Missing required file: '+str(path))
    seed=json.loads((work/'preparation.json').read_text())['seed']
    command=[sys.executable,'-u',str(ROOT/'rowers.py'),'optimise-advanced','--method','cmaes',
        '--config',str(source),'--search',str(work/'search.json'),
        '--fast-device',str(work/'device.json'),'--fast-spec',str(work/'fast.json'),
        '--retention-spec',str(work/'retention.json'),'--exe',str(ROOT/'src/rowers'),
        '--out',str(out),'--evaluations',str(a.evaluations),'--population',str(a.population),
        '--runs',str(a.runs),'--cores',str(a.cores),'--sigma',str(a.sigma),
        '--seed',str(a.proposal_seed),'--set','seed',str(seed)]
    if a.stage=='plan':command.append('--plan-only')
    elif a.stage=='resume':command.append('--resume')
    elif out.exists():raise SystemExit('Output exists. Use resume or choose a fresh --out.')
    print('Starting checkpoint: '+str(source),flush=True)
    print('Output: '+str(out),flush=True)
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    log=out.with_name(out.name+'.log')
    with log.open('a') as stream:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,cwd=ROOT,env=env)
        try:
            for line in process.stdout:
                print(line,end='',flush=True);stream.write(line);stream.flush()
            code=process.wait()
        except KeyboardInterrupt:
            process.terminate();process.wait();raise
    if code:raise SystemExit(code)

if __name__=='__main__':main()
