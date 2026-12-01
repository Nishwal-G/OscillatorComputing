"""Fixed-geometry transistor operating maps with global simulation parallelism.

Each job is one trajectory followed by the existing measurement routines. Results
are indexed by complete configurations (including seeds) and shared only when exact.
No objective, geometry or C++ physics is changed by this module.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from copy import deepcopy
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
import uuid
import numpy as np
from rowerlib.paths import PROJECT_ROOT, code_path
from rowerlib.simulation import Configuration, load_configuration, fingerprint, json_value
from rowerlib.objectives.device import check_source, stationary_config, simulate, measure
from rowerlib.experiments.switch_cycles import refine_timestep
from rowerlib.measurements.transistor import valid, locked, probability

VERSION=1
KINDS=('frequency','phase','amplitude')
DEFAULT_SETTINGS=PROJECT_ROOT/'templates/computing/transistor_maps.json'
LABELS={'frequency':'Input frequency / saved input frequency',
        'phase':'Control phase minus input phase [rad]',
        'amplitude':'Input force / saved input force'}


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(json_value(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(json_value(value),indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def validate_settings(s):
    if set(s)!={'version','control_amplitudes','frequency_ratios','relative_phases','input_amplitude_ratios'} or s['version']!=1:
        raise ValueError('Unknown/missing map settings or version')
    for key in ('control_amplitudes','frequency_ratios','relative_phases','input_amplitude_ratios'):
        a=np.asarray(s[key],dtype=float)
        if a.ndim!=1 or len(a)<2 or not np.all(np.isfinite(a)) or np.any(np.diff(a)<=0):
            raise ValueError(f'{key} must have >=2 finite strictly increasing values')
        if key.endswith('ratios') and np.any(a<=0):raise ValueError(f'{key} must be positive')
    if s['control_amplitudes'][0]!=0:raise ValueError('Control grid must start at zero')
    phases=np.asarray(s['relative_phases'])
    if phases[0]<-np.pi or phases[-1]>=np.pi:raise ValueError('Use distinct phases in [-pi, pi), without a duplicated endpoint')


def build_plan(base,p,settings,kinds,runs,seed,divisor):
    validate_settings(settings);check_source(base,p)
    if runs<1 or seed<0 or seed+runs>2**32 or divisor<1:raise ValueError('Invalid repeats, seeds or timestep divisor')
    if not kinds or any(k not in KINDS for k in kinds):raise ValueError('Unknown map')
    base=refine_timestep(base,divisor)
    xkeys={'frequency':'frequency_ratios','phase':'relative_phases','amplitude':'input_amplitude_ratios'}
    jobs={};maps={}
    for kind in kinds:
        xs=settings[xkeys[kind]];ys=settings['control_amplitudes'];cells=[]
        for iy,control in enumerate(ys):
            for ix,x in enumerate(xs):
                cfg=base
                if kind=='frequency':cfg=cfg.updated(**{'drives[0].period':base.values['drives'][0]['period']/x})
                elif kind=='phase':cfg=cfg.updated(**{'drives[1].period':base.values['drives'][0]['period'],
                    'drives[1].phase':base.values['drives'][0]['phase']+x})
                else:cfg=cfg.updated(**{'drives[0].amplitude':base.values['drives'][0]['amplitude']*x})
                check_source(cfg,p)
                # One physical timestep is shared by all maps. Output refinement alone
                # is not a convergence guarantee; preserve the supplied divisor explicitly.
                refs=[]
                for repeat in range(runs):
                    pair={}
                    for role,force,on in (('driven',control,True),('off',0.,True),
                                           ('control_only',control,False),('neither',0.,False)):
                        current=stationary_config(cfg.updated(seed=seed+repeat),p,force,on)
                        if force==0:
                            # An inactive control's phase has no physical effect. Keep the
                            # input reference clock unchanged; normalise only control phase.
                            current=current.updated(**{'drives[1].phase':0.})
                        key=digest(current.values)
                        jobs.setdefault(key,{'id':key,'configuration':current.values})
                        pair[role]=key
                    refs.append(pair)
                cells.append({'ix':ix,'iy':iy,'x':float(x),'control_amplitude':float(control),
                    'input_amplitude':float(cfg.values['drives'][0]['amplitude']),
                    'input_frequency':1/cfg.values['drives'][0]['period'],
                    'control_frequency':1/cfg.values['drives'][1]['period'],'repeats':refs})
        maps[kind]={'x':list(xs),'y':list(ys),'xlabel':LABELS[kind],'cells':cells}
    return {'version':VERSION,'runs':runs,'seed':seed,'dt_divisor':divisor,
            'base_configuration':base.values,'protocol':p,'settings':settings,'maps':maps,'jobs':jobs}


def run_job(job,protocol,exe,root,keep):
    start=time.monotonic()
    folder=Path(root)/'jobs'/job['id']/('attempt_'+uuid.uuid4().hex[:12])
    try:
        cfg=Configuration(deepcopy(job['configuration']))
        reader=simulate(cfg,exe,folder,keep)
        measurements,_=measure(reader,cfg,protocol,protocol['stationary']['window'])
        return {'job_id':job['id'],'status':'ok','seconds':time.monotonic()-start,
                'measurements':measurements,'attempt':str(folder.relative_to(root))}
    except Exception as e:
        return {'job_id':job['id'],'status':'error','seconds':time.monotonic()-start,
                'error':f'{type(e).__name__}: {e}','attempt':str(folder.relative_to(root))}


def completed_records(out,plan):
    records={}
    for key in plan['jobs']:
        path=Path(out)/'jobs'/key/'result.json'
        if path.exists():
            r=read(path)
            if r.get('job_id')!=key:raise ValueError(f'Checkpoint identity mismatch: {path}')
            records[key]=r
    return records


def execute(plan,out,exe,cores,keep=False,worker=run_job):
    """Spawn workers across the entire map, not a separate pool per grid point."""
    out=Path(out);records=completed_records(out,plan)
    todo=[job for key,job in plan['jobs'].items() if records.get(key,{}).get('status')!='ok']
    total=len(plan['jobs']);start=time.monotonic();finished=0
    print(f'{total} unique trajectories; {total-len(todo)} cached; {len(todo)} to run; up to {cores} workers.',flush=True)
    if not todo:return records
    workers=min(cores,len(todo));iterator=iter(todo)
    # Spawn avoids sharing mutable analysis state and lets Python phase analysis use
    # multiple CPUs too. Bound in-flight submissions to avoid queuing huge payloads.
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={}
        def submit():
            try:job=next(iterator)
            except StopIteration:return False
            pending[pool.submit(worker,job,plan['protocol'],str(exe),str(out),keep)]=job['id']
            return True
        for _ in range(2*workers):
            if not submit():break
        try:
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    key=pending.pop(future);record=future.result()
                    if record.get('job_id')!=key:raise ValueError('Worker returned wrong job identity')
                    atomic(out/'jobs'/key/'result.json',record);records[key]=record;finished+=1
                    atomic(out/'progress.json',{'total':total,'recorded':len(records),'finished_this_invocation':finished,
                        'errors':sum(r['status']!='ok' for r in records.values()),'elapsed_seconds':time.monotonic()-start})
                    if finished==1 or finished%max(1,len(todo)//100)==0 or finished==len(todo):
                        print(f'Finished {finished}/{len(todo)} this invocation; elapsed {(time.monotonic()-start)/60:.1f} min',flush=True)
                    if record['status']!='ok':print(f'FAILED {key[:12]}: {record["error"]}',flush=True)
                    submit()
        except BaseException:
            for future in pending:future.cancel()
            print('Stopping submissions; waiting for active workers. Completed checkpoints are retained.',flush=True)
            raise
    return records


def stats(values):
    values=[float(v) for v in values if v is not None and np.isfinite(v)]
    return {'mean':float(np.mean(values)) if values else None,
            'sem':float(np.std(values,ddof=1)/np.sqrt(len(values))) if len(values)>1 else None,'n':len(values)}


def prob(flags):
    p=probability(flags)
    p['wilson95_all']=probability([bool(v) if v is not None else False for v in flags])['wilson95']
    return p


def summarise(plan,records):
    criteria=plan['protocol']['criteria'];summary={}
    for kind,m in plan['maps'].items():
        cells=[]
        for cell in m['cells']:
            paired=cell['repeats'];ready=all(key in records for pair in paired for key in pair.values())
            row={k:v for k,v in cell.items() if k!='repeats'}
            row.update(complete=ready,total_repeats=len(paired))
            if not ready:
                row['missing_jobs']=len({k for pair in paired for k in pair.values() if k not in records})
                cells.append(row);continue
            outputs=list(map(str,Configuration(plan['base_configuration']).targets('output')))
            metrics={b:{'R':[],'off_R':[],'leakage_R':[],'difference_R':[],'contrast':[],
                        'relative_mismatch':[],'slips':[],'amplitude':[],
                        'locked':[],'gate':[],'failure_R':0,'failure_frequency':0,'failure_slips':0,'invalid':0} for b in outputs}
            joint=[];gated=[];input_flags=[]
            def result(key):return records[key].get('measurements') if records[key]['status']=='ok' else None
            for pair in paired:
                cases={role:result(key) for role,key in pair.items()}
                driven=cases['driven'];off=cases['off'];control=cases['control_only'];neither=cases['neither']
                inp=driven['input'] if driven else {};inp_off=off['input'] if off else {}
                input_flags.append(locked(inp,criteria) if valid(inp) else None)
                all_on=[];all_gate=[]
                for b in outputs:
                    d=driven['outputs'][b] if driven else {};o=off['outputs'][b] if off else {}
                    c=control['outputs'][b] if control else {};n=neither['outputs'][b] if neither else {}
                    target=metrics[b];ok=valid(d)
                    flag=locked(d,criteria) if ok else None
                    target['locked'].append(flag);all_on.append(flag)
                    if ok:
                        r=d['phase_consistency_R'];target['R'].append(r)
                        target['relative_mismatch'].append(d['relative_frequency_mismatch'])
                        target['slips'].append(d['slip_candidates_total'])
                        target['amplitude'].append(driven['fourier'][b]['amplitude'])
                        target['failure_R']+=int(r<criteria['on_min'])
                        target['failure_frequency']+=int(abs(d['relative_frequency_mismatch'])>criteria['frequency_tolerance'])
                        target['failure_slips']+=int(d['slip_candidates_total']>criteria['max_slips'])
                    else:target['invalid']+=1
                    if valid(o):target['off_R'].append(o['phase_consistency_R'])
                    if valid(c):target['leakage_R'].append(c['phase_consistency_R'])
                    if ok and valid(o):
                        a=d['phase_consistency_R'];z=o['phase_consistency_R']
                        target['difference_R'].append(a-z)
                        if a+z>1e-12:target['contrast'].append((a-z)/(a+z))
                    g=None
                    if all(valid(v) for v in (d,o,c,n,inp,inp_off)):
                        g=bool(locked(d,criteria) and locked(inp,criteria) and locked(inp_off,criteria) and
                            max(o['phase_consistency_R'],c['phase_consistency_R'],n['phase_consistency_R'])<=criteria['off_max'])
                    target['gate'].append(g);all_gate.append(g)
                joint.append(None if not valid(inp) or any(v is None for v in all_on)
                             else bool(locked(inp,criteria) and all(all_on)))
                gated.append(None if any(v is None for v in all_gate) else bool(all(all_gate)))
            row.update(joint_on=prob(joint),joint_gate=prob(gated),input_locked=prob(input_flags),outputs={})
            for b,data in metrics.items():
                row['outputs'][b]={k:(prob(v) if k in ('locked','gate') else stats(v) if isinstance(v,list) else v) for k,v in data.items()}
            cells.append(row)
        summary[kind]={'x':m['x'],'y':m['y'],'xlabel':m['xlabel'],'cells':cells}
    return summary


def report(plan,records,out):
    # All plotting is on the parent after workers finish, never in worker processes.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary=summarise(plan,records);atomic(out/'summary.json',summary)
    for kind,m in summary.items():
        flat=[]
        for c in m['cells']:
            if not c['complete']:
                flat.append({'x':c['x'],'control_amplitude':c['control_amplitude'],'bead':'joint','complete':False,'missing_jobs':c['missing_jobs']});continue
            for b,d in c['outputs'].items():
                row={k:c[k] for k in ('x','control_amplitude','input_amplitude','input_frequency','control_frequency','complete','total_repeats')}
                row.update(bead=b,joint_on_all=c['joint_on']['fraction_all'],joint_gate_all=c['joint_gate']['fraction_all'],
                    input_locked_all=c['input_locked']['fraction_all'])
                for group in ('joint_on','joint_gate','input_locked'):
                    for field,value in c[group].items():
                        if isinstance(value,list):row[f'{group}_{field}_low'],row[f'{group}_{field}_high']=value
                        else:row[f'{group}_{field}']=value
                for key,value in d.items():
                    if isinstance(value,dict):
                        for field,v in value.items():
                            if isinstance(v,list):
                                row[f'{key}_{field}_low'],row[f'{key}_{field}_high']=v
                            else:row[f'{key}_{field}']=v
                    else:row[key]=value
                flat.append(row)
        if flat:
            fields=list(dict.fromkeys(k for r in flat for k in r))
            with (out/f'{kind}_summary.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
        def panel(ax,getter,title,limits=None):
            grid=np.full((len(m['y']),len(m['x'])),np.nan)
            for c in m['cells']:
                if c['complete']:
                    value=getter(c)
                    if value is not None:grid[c['iy'],c['ix']]=value
            cmap=plt.get_cmap('viridis').copy();cmap.set_bad('lightgrey')
            im=ax.pcolormesh(m['x'],m['y'],grid,shading='nearest',cmap=cmap,
                             **({'vmin':limits[0],'vmax':limits[1]} if limits else {}))
            ax.set(xlabel=m['xlabel'],ylabel='Control force amplitude',title=title,
                   xlim=(min(m['x']),max(m['x'])),ylim=(min(m['y']),max(m['y'])))
            if kind=='amplitude':
                fin=plan['base_configuration']['drives'][0]['amplitude'];x=np.array(m['x'])
                for ratio,style in ((1.,'--'),(.5,':')):ax.plot(x,ratio*fin*x,'w'+style,lw=1,label=f'Fc={ratio:g} Fin')
                ax.set_ylim(min(m['y']),max(m['y']));ax.legend(fontsize=7)
            plt.colorbar(im,ax=ax)
        fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
        for ax,key,title in zip(axes,('joint_on','joint_gate','input_locked'),
                ('Input + all outputs locked / all repeats','Joint gating success / all repeats','Input locked / all repeats')):
            panel(ax,lambda c,k=key:c[k]['fraction_all'],title,(0,1))
        fig.suptitle(f'{kind}: fixed geometry; grey = unfinished; {plan["runs"]} repeats per cell')
        fig.savefig(out/f'{kind}_joint.png',dpi=160);plt.close(fig)
        for b in map(str,Configuration(plan['base_configuration']).targets('output')):
            fields=(('R','Driven coherence',(0,1)),('off_R','Zero-control coherence',(0,1)),
                    ('leakage_R','Control-only coherence',(0,1)),('relative_mismatch','Relative frequency mismatch',None),
                    ('slips','Mean phase-slip count',None),('amplitude','Input-frequency displacement',None))
            fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
            for ax,(key,title,limits) in zip(axes.flat,fields):panel(ax,lambda c,k=key:c['outputs'][b][k]['mean'],title,limits)
            fig.suptitle(f'{kind}: output {b}; means over valid measurements')
            fig.savefig(out/f'{kind}_output_{b}.png',dpi=160);plt.close(fig)
            fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
            panel(axes[0],lambda c:c['outputs'][b]['locked']['fraction_all'],'Output locked / all repeats',(0,1))
            panel(axes[1],lambda c:c['outputs'][b]['difference_R']['mean'],'Paired coherence increase',(-1,1))
            panel(axes[2],lambda c:c['outputs'][b]['contrast']['mean'],'Paired gating contrast',(-1,1))
            fig.savefig(out/f'{kind}_output_{b}_gating.png',dpi=160);plt.close(fig)
    (out/'README.md').write_text('Maps use fixed geometry. joint_on requires input and all outputs locked.\n'
        'joint_gate also requires input locking at zero control, low zero-control output coherence, '
        'and low control-only/neither coherence. It is a paired stationary gating test, not a phase-intervention test.\n'
        'Invalid/failed repeats count as unsuccessful in all-repeat fractions. Unfinished cells are grey.\n'
        'summary.json and CSVs contain conditional/all-repeat Wilson intervals, valid counts and overlapping failure counts.\n'
        'Shared baselines make neighbouring cells statistically dependent; do not treat cells as independent repeats.\n')
    return summary


@contextmanager
def output_lock(out):
    import fcntl
    with (Path(out)/'run.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another map/report process is using this output directory')
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,help='Saved best.json; geometry remains fixed')
    p.add_argument('--protocol',type=Path,help='Device protocol override; otherwise embedded checkpoint protocol')
    p.add_argument('--settings',type=Path,default=DEFAULT_SETTINGS)
    p.add_argument('--map',choices=(*KINDS,'all'),default='all')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--exe',type=Path,default=PROJECT_ROOT/'src/rowers')
    p.add_argument('--runs',type=int,default=10);p.add_argument('--cores',type=int,default=10)
    p.add_argument('--seed',type=int,default=645250000);p.add_argument('--dt-divisor',type=int,default=2)
    p.add_argument('--keep',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--plan-only',action='store_true',help='Validate and count trajectories; no simulations or output writes')
    p.add_argument('--report-only',action='store_true',help='Regenerate reports from saved plan/checkpoints; no simulator needed')
    p.add_argument('--smoke',action='store_true',help='Three points per axis and one repeat, preserving physical timing')
    a=p.parse_args(argv);a.out=a.out.resolve()
    if a.report_only:
        if a.plan_only or a.resume:p.error('--report-only cannot combine with --plan-only/--resume')
        saved=read(a.out/'plan.json')
        with output_lock(a.out):report(saved['plan'],completed_records(a.out,saved['plan']),a.out/'reports')
        print(f'Reports regenerated: {a.out}/reports');return
    if a.config is None:p.error('--config is required')
    if min(a.runs,a.cores,a.dt_divisor)<1 or not 0<=a.seed<a.seed+a.runs<=2**32:p.error('Invalid numerical settings')
    record=read(a.config);record=record.get('best',record);base=load_configuration(a.config)
    protocol=read(a.protocol) if a.protocol else record.get('protocol',{}).get('device')
    if protocol is None:p.error('Checkpoint has no device protocol; supply --protocol PATH_TO_DEVICE_JSON')
    settings=read(a.settings);validate_settings(settings)
    if a.smoke:
        a.runs=1
        settings=deepcopy(settings)
        for key in ('control_amplitudes','frequency_ratios','relative_phases','input_amplitude_ratios'):
            v=settings[key];settings[key]=[v[i] for i in sorted({0,len(v)//2,len(v)-1})]
    training=record.get('protocol',{})
    if training.get('runs') and base.values['seed']>=0:
        seeds={(base.values['seed']+i)%2**32 for i in range(training['runs'])}
        if seeds.intersection(range(a.seed,a.seed+a.runs)):p.error('Map seeds overlap training seeds')
    kinds=KINDS if a.map=='all' else (a.map,)
    plan=build_plan(base,protocol,settings,kinds,a.runs,a.seed,a.dt_divisor)
    print(f'Grid cells: {sum(len(m["cells"]) for m in plan["maps"].values())}; unique trajectories: {len(plan["jobs"])}; repeats: {a.runs}',flush=True)
    if a.plan_only:return
    if not a.exe.is_file():p.error('Missing executable; build src/rowers or specify --exe')
    signature={'version':VERSION,'plan_sha256':digest(plan),'executable_sha256':fingerprint(a.exe),'keep':a.keep,
        'code_sha256':{name:fingerprint(code_path(name)) for name in ('simulation.py','bead_analysis.py','signal_switch.py',
            'diagnose_switch.py','transistor_device.py','transistor_measurements.py','switch_cycles.py')},
        'runner_sha256':fingerprint(__file__)}
    if a.resume:
        if not (a.out/'plan.json').is_file():p.error('--resume requires an existing plan.json')
    else:a.out.mkdir(parents=True,exist_ok=False)
    with output_lock(a.out):
        if a.resume:
            if read(a.out/'plan.json')['signature']!=signature:raise ValueError('Resume settings/code/executable differ. Use the original command or a fresh output.')
        else:atomic(a.out/'plan.json',{'signature':signature,'plan':plan,'source':str(a.config.resolve()),
            'source_sha256':fingerprint(a.config),'arguments':vars(a) | {'config':str(a.config),'out':str(a.out),'exe':str(a.exe),'settings':str(a.settings),'protocol':str(a.protocol) if a.protocol else None}})
        # Prevent BLAS oversubscription in newly spawned workers. The parent does
        # plotting only after simulation; each worker should use one CPU thread.
        for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            os.environ[variable]='1'
        records=execute(plan,a.out,a.exe.resolve(),a.cores,a.keep)
        report(plan,records,a.out/'reports')
        errors=sum(r['status']!='ok' for r in records.values())
        print(f'Finished. Reports: {a.out}/reports; failed trajectories: {errors}',flush=True)
        if errors:raise SystemExit('Some trajectories failed; inspect jobs/*/result.json. --resume retries failures and missing jobs.')


if __name__=='__main__':main()
