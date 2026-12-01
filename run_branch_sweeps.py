#!/usr/bin/env python3
"""Rigid input/control branch translations; uses existing rowers.py validation.
Python 3.9+. Install beside rowers.py. No changes to the engine or objective.
"""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def translated(config, pair, offset):
    import numpy as np
    cfg = deepcopy(config)
    xy = np.column_stack([cfg['reference_x'], cfg['reference_y']]).astype(float)
    centre = xy[list(pair)].mean(axis=0)
    direction = centre - xy[4]
    distance = float(np.linalg.norm(direction))
    if distance == 0 or distance + offset <= 0:
        raise ValueError('Pair midpoint would cross the junction.')
    xy[list(pair)] += offset * direction / distance
    cfg['reference_x'], cfg['reference_y'] = xy[:, 0].tolist(), xy[:, 1].tolist()
    # Basic reference-position check; engine and existing check_source still apply.
    for i in range(len(xy)):
        for j in range(i):
            if np.linalg.norm(xy[i]-xy[j]) <= 2*float(cfg['bead_radius']):
                raise ValueError('Overlapping reference bead positions.')
    return cfg, distance + offset

def plan(args):
    import math
    source = Path(args.source).resolve()
    checkpoint = read(source)
    cfg = checkpoint['configuration']
    if cfg['num_beads'] != 7:
        raise ValueError('This experiment is defined for the seven-bead device.')
    if cfg.get('groups', {}).get('input') != [0] or cfg.get('groups', {}).get('control') != [2]:
        raise ValueError('Expected input drive bead 0 and control drive bead 2.')
    protocol = deepcopy(checkpoint['protocol']['device'])
    retention = deepcopy(checkpoint['protocol']['retention'])
    retention['count'] = 3
    protocol['cycles'].update({k:retention[k] for k in ['count','block_duration','window','stride']})
    offsets = sorted(set(args.offsets + [0.0]))
    if not all(math.isfinite(x) for x in offsets) or args.runs < 2:
        raise ValueError('Need finite offsets and at least two repeats.')
    train = int(cfg['seed'])
    ntrain = int(checkpoint['protocol']['runs'])
    if max(train,args.seed) < min(train+ntrain,args.seed+args.runs):
        raise ValueError('Evaluation seeds overlap the training seeds.')
    points = []
    configs = {}
    for branch, pair in [('control',(2,3)),('input',(0,1))]:
        for offset in offsets:
            name = 'baseline' if offset == 0 else f'{branch}_{"minus" if offset<0 else "plus"}_{abs(offset):g}'
            altered, distance = translated(cfg,pair,offset)
            altered['seed'] = args.seed
            configs[name] = {'configuration':altered}
            points.append({'branch':branch,'pair':list(pair),'offset':offset,'midpoint_distance':distance,'name':name})
    out = Path(args.out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'configs').mkdir()
    write(out/'source.json',checkpoint)
    write(out/'protocol.json',protocol)
    write(out/'retention.json',retention)
    for name,c in configs.items():write(out/'configs'/f'{name}.json',c)
    manifest = {'version':1,'source':str(source),'source_sha256':sha(source),'runs':args.runs,'seed':args.seed,
                'offsets':offsets,'points':points,'unique_points':list(configs),'dt_divisor':1,
                'description':'Negative offset moves pair midpoint towards junction; both beads translated identically. All angles and drives fixed.'}
    manifest['hashes'] = {str(p.relative_to(out)):sha(p) for p in [out/'source.json',out/'protocol.json',out/'retention.json',*sorted((out/'configs').glob('*.json'))]}
    write(out/'plan.json',manifest)
    print(f'Prepared {len(configs)} unique geometries; baseline shared by both sweeps.')
    print(f'{args.runs} matched repeats per geometry per stage; cycles then phase.')
    print(f'Output: {out}')

def verify(out):
    m = read(out/'plan.json')
    for name,digest in m['hashes'].items():
        if sha(out/name) != digest:raise ValueError(f'Planned input changed: {name}')
    return m

def run(args):
    import fcntl
    from rowerlib.simulation import load_configuration
    from rowerlib.objectives.device import check_source
    out=Path(args.out).resolve()
    m=verify(out)
    lock=(out/'run.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:raise ValueError('This sweep is already running.')
    protocol=read(out/'protocol.json')
    for name in m['unique_points']:
        check_source(load_configuration(out/'configs'/f'{name}.json'),protocol)
    engine=ROOT/'src'/'rowers'
    fingerprint={'engine':sha(engine),'python_sources':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'rowerlib').rglob('*.py'))}}
    fp=out/'execution_code.json'
    if fp.exists() and read(fp)!=fingerprint:raise ValueError('Engine or pipeline changed since this sweep started.')
    if not fp.exists():write(fp,fingerprint)
    env=os.environ.copy()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
    for number,name in enumerate(m['unique_points'],1):
        point=out/name;point.mkdir(exist_ok=True)
        for stage in ['cycles','phase']:
            target=point/stage
            done=point/f'{stage}.complete.json'
            if done.exists():
                print(f'Skipping completed {name}/{stage}',flush=True);continue
            if target.exists():
                raise ValueError(f'Incomplete stage exists: {target}. Preserve or rename that stage folder before rerunning; completed stages are retained.')
            command=[sys.executable,'-u',str(ROOT/'rowers.py'),stage,'--work',str(out),'--config',str(out/'configs'/f'{name}.json'),
                     '--protocol',str(out/'protocol.json'),'--out',str(target),'--runs',str(m['runs']),'--cores',str(args.cores),
                     '--seed',str(m['seed']),'--dt-divisors','1']
            print(f'Geometry {number}/{len(m["unique_points"])}: {name}; stage {stage}',flush=True)
            with (point/f'{stage}.log').open('a') as log:
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                try:
                    for line in process.stdout:
                        print(line,end='',flush=True);log.write(line);log.flush()
                    code=process.wait()
                except KeyboardInterrupt:
                    process.terminate();process.wait();raise
            if code:raise RuntimeError(f'{name}/{stage} failed; see {point/stage}.log')
            results=read(target/'dt1'/'measurements'/'results.json')
            if len(results)!=m['runs']:raise ValueError('Unexpected repeat count.')
            if [r['seed'] for r in results]!=list(range(m['seed'],m['seed']+m['runs'])):raise ValueError('Unexpected repeat seeds.')
            write(done,{'runs':len(results),'command':command})
        report(args)
    print('ALL BRANCH SWEEPS COMPLETED. See summary.csv and branch_sweeps.png.',flush=True)

def report(args):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from rowerlib.objectives.retention import retention_score
    out=Path(args.out).resolve();m=verify(out)
    protocol=read(out/'protocol.json');spec=read(out/'retention.json')
    outputs=read(out/'source.json')['configuration']['groups']['output']
    summary=[];details=[]
    def stats(v):
        v=np.asarray(v,dtype=float)
        return float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else 0.
    for point in m['points']:
        folder=out/point['name']
        if not all((folder/f'{s}.complete.json').exists() for s in ['cycles','phase']):continue
        data=read(folder/'cycles'/'dt1'/'measurements'/'results.json')
        row={k:point[k] for k in ['branch','offset','midpoint_distance','name']}
        retention=[]
        for i,r in enumerate(data):
            _,v=retention_score(r['cycles'],protocol['criteria'],spec,outputs)
            retention.append(v)
            details.append({'branch':point['branch'],'offset':point['offset'],'repeat':i,'seed':r['seed'],'p_on':v['p_on'],'p_off':v['p_off']})
        for k in ['p_on','p_off']:row[k],row[k+'_sem']=stats([v[k] for v in retention])
        row['all_windows_pass_fraction']=float(np.mean([all(b['passed']==b['assessed'] for b in v['blocks']) for v in retention]))
        path=folder/'phase'/'dt1'/'measurements'/'reports'/'phase_response.csv'
        with path.open() as f:phase=list(csv.DictReader(f))
        for bead in outputs:
            for control in ['low','high']:
                for direction,sign in [('negative',-1),('positive',1)]:
                    selected=[v for v in phase if v['bead']==str(bead) and v['control']==control and float(v['shift'])*sign>0]
                    if len(selected)!=m['runs']:raise ValueError('Unexpected number of phase responses.')
                    good=[v for v in selected if v['status']=='ok' and np.isfinite(float(v['following_quality']))]
                    prefix=f'b{bead}_{control}_{direction}'
                    row[prefix+'_valid']=len(good)
                    # Invalid repeats score zero; never silently improve mean by excluding them.
                    q=[float(v['following_quality']) if v in good else 0. for v in selected]
                    row[prefix+'_Q'],row[prefix+'_Q_sem']=stats(q)
                    angles=[float(v['phase_change_rad']) for v in good if np.isfinite(float(v['phase_change_rad']))]
                    row[prefix+'_phase_rad']=float(np.angle(np.mean(np.exp(1j*np.array(angles))))) if angles else None
        summary.append(row)
    if not summary:
        print('No complete geometry yet.',flush=True);return
    for filename,rows in [('summary.csv',summary),('retention_per_repeat.csv',details)]:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for i,branch in enumerate(['control','input']):
        rows=sorted([r for r in summary if r['branch']==branch],key=lambda r:r['offset'])
        if not rows:continue
        x=[r['offset'] for r in rows]
        for k,label in [('p_on','ON'),('p_off','OFF')]:
            axes[i,0].errorbar(x,[r[k] for r in rows],yerr=[r[k+'_sem'] for r in rows],marker='o',label=label)
        for j,bead in enumerate(outputs,1):
            for direction,style in [('negative','-'),('positive','--')]:
                for control,alpha in [('high',1.),('low',.35)]:
                    key=f'b{bead}_{control}_{direction}_Q'
                    axes[i,j].errorbar(x,[r[key] for r in rows],yerr=[r[key+'_sem'] for r in rows],marker='o',ls=style,alpha=alpha,label=f'{control}, {direction} shift')
            axes[i,j].set_title(f'{branch.capitalize()} pair: bead {bead} phase following')
            axes[i,j].set_ylabel('Following quality Q (invalid = 0)')
        axes[i,0].set_title(f'{branch.capitalize()} pair: joint retention')
        axes[i,0].set_ylabel('Fraction of assessed windows passing')
        for ax in axes[i]:
            ax.axvline(0,color='grey',lw=1);ax.set_ylim(-.03,1.03);ax.grid(alpha=.2)
            ax.set_xlabel('Pair translation: negative = towards junction')
            ax.legend(fontsize=8)
    fig.suptitle(f'Fixed internal pair spacing; {m["runs"]} matched repeats; error bars = repeat SEM')
    fig.savefig(out/'branch_sweeps.png',dpi=170)
    fig.savefig(out/'branch_sweeps.pdf')
    plt.close(fig)
    print(f'Summary updated: {len(summary)}/{len(m["points"])} sweep points (shared baseline counted twice).',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    p=sub.add_parser('plan');p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--offsets',nargs='+',type=float,default=[-2,-1,0,1,2]);p.add_argument('--runs',type=int,default=10);p.add_argument('--seed',type=int,default=1852500000)
    for name in ['run','report']:
        p=sub.add_parser(name);p.add_argument('--out',required=True);p.add_argument('--cores',type=int,default=30)
    args=parser.parse_args()
    if getattr(args,'cores',1)<1:parser.error('cores must be positive')
    try:{'plan':plan,'run':run,'report':report}[args.stage](args)
    except (ValueError,RuntimeError,FileNotFoundError) as e:raise SystemExit(str(e))

if __name__=='__main__':main()
