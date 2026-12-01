"""Reproducible event experiments. New CLI, no changes to optimisation modules."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from copy import deepcopy
import csv,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from .analysis import analyse,phase_quality,plot_trace
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plan(a):
    from rowerlib.simulation import load_configuration
    from rowerlib.objectives.device import check_source,stationary_config,cycle_config
    source=Path(a.source).resolve();record=read(source);cfg=load_configuration(source)
    p=deepcopy(read(a.protocol) if a.protocol else record['protocol']['device']);check_source(cfg,p)
    if a.beat_periods<=0 or not np.isfinite(a.beat_periods):raise ValueError('Positive finite beat count required')
    if a.wall_height<=0 or a.r3_reference<=0:raise ValueError('Positive wall height and reference distance required')
    if a.runs<2:raise ValueError('At least two repeats required')
    if a.mode=='detuning' and any(1+d<=0 for d in a.values):raise ValueError('Control frequency must be positive')
    if a.mode=='common' and any(v<=0 for v in a.values):raise ValueError('Frequency ratios must be positive')
    if any(f<=0 for f in a.control_fractions):raise ValueError('High-control fractions must be positive')
    if any(not np.isfinite(x) for x in [*a.values,*a.control_fractions,a.wall_height,a.r3_reference]):raise ValueError('Finite values required')
    if 'protocol' in record and 'runs' in record['protocol']:
        tr=int(cfg.values['seed']);nr=record['protocol']['runs']
        if max(tr,a.seed)<min(tr+nr,a.seed+a.runs):raise ValueError('Seeds overlap training')
    P=cfg.values['drives'][0]['period'];settle=a.settle
    if a.smoke:
        p['stationary']={'duration':30*P,'window':[20*P,28*P]}
        p['phase'].update(time=12*P,pre=[5*P,10*P],post=[20*P,28*P])
        p['cycles'].update(count=1,block_duration=20*P,window=5*P,stride=P,dwell_windows=2)
        settle=5*P
        drives=deepcopy(cfg.values['drives'])
        for d in drives:d['start']=0
        cfg=cfg.updated(drives=drives)
    if settle<0 or settle+p['cycles']['window']>=p['cycles']['block_duration']:raise ValueError('Settling/window exceeds block duration')
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False);(out/'tasks').mkdir()
    jobs=[];cells=[];cellid=0
    models=a.models if a.mode=='mobility' else ['saved']
    values=[1.] if a.mode=='mobility' else a.values
    for model in models:
      for value in values:
       for fraction in a.control_fractions:
        cellid+=1;label=f'cell_{cellid:03d}';base=cfg
        drives=deepcopy(base.values['drives']);basefreq=1/P
        if a.mode=='common':
            for d in drives:d['period']/=value
        if a.mode=='detuning':drives[1]['period']=drives[0]['period']/(1+value)
        base=base.updated(drives=drives)
        if model!='saved':base=base.updated(mobility='oseen' if model=='r3_test' else model,**({'wall_height':a.wall_height,'shear_x':0.,'shear_y':0.} if model=='blake' else {}))
        if model=='r3_test' and base.values['temperature']!=0:raise ValueError('r3_test is deterministic only')
        protocol=deepcopy(p);protocol['control_ratio']*=fraction;check_source(base,protocol)
        # Extend detuned observations to cover chosen beat count after settling.
        if a.mode=='detuning' and value!=0:
            beat=1/(abs(value)*basefreq);length=max(protocol['cycles']['block_duration'],settle+protocol['cycles']['window']+a.beat_periods*beat)
            protocol['cycles']['block_duration']=length
            start=protocol['phase']['post'][0];stop=max(protocol['phase']['post'][1],start+a.beat_periods*beat)
            protocol['phase']['post'][1]=stop;protocol['stationary']['duration']=max(protocol['stationary']['duration'],stop+2*P)
        cells.append({'id':label,'model':model,'value':value,'control_fraction':fraction,'protocol':protocol,'settle':settle,'outputs':base.targets('output'),'input':base.targets('input')[0]})
        for repeat in range(a.runs):
            current=base.updated(seed=a.seed+repeat)
            cy,blocks=cycle_config(current,protocol)
            modes=[('cycles',cy,blocks)]
            if not a.cycles_only:
                high=protocol['control_ratio']*current.values['drives'][0]['amplitude']
                for mode,amp in [('low',0.),('high',high)]:
                    for suffix,shift in [('base',0.),('negative',min(protocol['phase']['shifts'])),('positive',max(protocol['phase']['shifts']))]:
                        cc=stationary_config(current,protocol,amp,shift=shift)
                        modes.append((mode+'_'+suffix,cc,[{'index':0,'start':protocol['stationary']['window'][0],'stop':cc.values['total_time']-2*P,'on':mode=='high'}]))
            for mode,conf,blocks in modes:
                task={'id':f'{label}_r{repeat:03d}_{mode}','cell':label,'repeat':repeat,'mode':mode,'model':model,'configuration':conf.values,'blocks':blocks,'protocol':protocol,'settle':settle if mode=='cycles' else 0.,'r3_reference':a.r3_reference}
                write(out/'tasks'/(task['id']+'.json'),task);jobs.append(task['id'])
    manifest={'version':1,'source':str(source),'source_sha256':sha(source),'mode':a.mode,'smoke':a.smoke,'runs':a.runs,'seed':a.seed,'cells':cells,'jobs':jobs,'note':'Event phase uses reference crossings, not legacy mean crossing. Threshold results must be compared using the same phase convention.'}
    manifest['task_sha256']={j:sha(out/'tasks'/(j+'.json')) for j in jobs}
    write(out/'source.json',record);write(out/'plan.json',manifest)
    steps=sum(int(read(out/'tasks'/(j+'.json'))['configuration']['total_time']/read(out/'tasks'/(j+'.json'))['configuration']['dt']) for j in jobs)
    print(f'Prepared {len(cells)} cells, {len(jobs)} trajectories; approximately {steps:,} integration steps total.');print(out)

def execute(taskfile,exe):
    task=read(taskfile);folder=taskfile.parent.parent/'runs'/task['id'];folder.mkdir(parents=True,exist_ok=True)
    from rowerlib.simulation import load_configuration,run_simulation
    config=load_configuration(taskfile)
    # Worker subprocess owns environment; avoid cross-thread mobility leakage.
    os.environ['ROWERS_RECORD_EVENTS']='1';os.environ.pop('ROWERS_TEST_R3_REFERENCE',None)
    if task['model']=='r3_test':os.environ['ROWERS_TEST_R3_REFERENCE']=str(task['r3_reference'])
    reader=run_simulation(config,exe,folder/'raw');del reader
    write(folder/'eventlab_metadata.json',{'model':task['model'],'base_mobility':config.values['mobility'],'r3_reference':task['r3_reference'] if task['model']=='r3_test' else None,'phase':'filtered positive reference crossings','exe_sha256':sha(exe),'task_sha256':sha(taskfile)})
    analyse(folder,config,task['protocol'],task['blocks'],task['settle'])
    if task['mode']=='cycles':plot_trace(folder)
    write(folder/'complete.json',{'task_sha256':sha(taskfile),'exe_sha256':sha(exe)})

def run(a):
    import fcntl
    out=Path(a.out).resolve();m=read(out/'plan.json');exe=Path(a.exe).resolve()
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.cores<1:raise ValueError('cores must be positive')
    # Freeze engine and Python implementation used for this experiment.
    stamp={'exe':sha(exe),'sources':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'rowerlib').rglob('*.py'))}}
    if (out/'execution.json').exists() and read(out/'execution.json')!=stamp:raise ValueError('Code changed since this experiment started; use a new output folder')
    write(out/'execution.json',stamp);pending=[]
    for job in m['jobs']:
        task=out/'tasks'/(job+'.json')
        if sha(task)!=m['task_sha256'][job]:raise ValueError('Task modified: '+job)
        folder=out/'runs'/job;done=folder/'complete.json'
        if done.exists():
            if read(done)!={'task_sha256':sha(task),'exe_sha256':sha(exe)}:raise ValueError('Stale completion: '+job)
            continue
        if (folder/'raw').exists():raise ValueError('Incomplete task preserved at '+str(folder)+'; rename that task folder before retrying')
        pending.append(task)
    env=os.environ.copy()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1'
    def launch(task):
        folder=out/'runs'/task.stem;folder.mkdir(parents=True,exist_ok=True)
        with (folder/'worker.log').open('w') as log:
            r=subprocess.run([sys.executable,str(ROOT/'eventlab.py'),'worker','--task',str(task),'--exe',str(exe)],stdout=log,stderr=subprocess.STDOUT,env=env)
        return task.stem,r.returncode
    failures=[];start=time.monotonic();print(f'{len(pending)} pending trajectories; up to {a.cores} workers',flush=True)
    with ThreadPoolExecutor(max_workers=a.cores) as pool:
        futures=[pool.submit(launch,t) for t in pending]
        for i,f in enumerate(as_completed(futures),1):
            name,code=f.result()
            if code:failures.append(name)
            print(f'{i}/{len(pending)} finished: {name}; exit={code}; elapsed={(time.monotonic()-start)/60:.1f} min',flush=True)
    write(out/'failures.json',failures);report(a)
    if failures:raise SystemExit(f'{len(failures)} tasks failed; inspect failures.json and worker.log')
    print('ALL EVENT EXPERIMENTS COMPLETED',flush=True)

def report(a):
    from rowerlib.simulation import load_configuration
    out=Path(a.out).resolve();m=read(out/'plan.json');per=[]
    for cell in m['cells']:
      for rep in range(m['runs']):
        prefix=f"{cell['id']}_r{rep:03d}_";cy=out/'runs'/(prefix+'cycles')
        if not (cy/'complete.json').exists():continue
        row={'cell':cell['id'],'model':cell['model'],'value':cell['value'],'control_fraction':cell['control_fraction'],'repeat':rep,**read(cy/'event_summary.json')};row.pop('slips_clock')
        windows=read(cy/'windows.json')
        for bead in cell['outputs']:
            for state in [True,False]:
                selected=[w for w in windows if w['bead']==bead and w['on']==state]
                for regime in ['locked','slipping','unlocked_no_confirmed_slip','invalid']:
                    row[f'regime_{regime}_{"on" if state else "off"}_b{bead}']=float(np.mean([w['regime']==regime for w in selected])) if selected else None
        for bead,count in read(cy/'event_summary.json')['slips_clock'].items():row['slips_b'+bead]=count
        for mode in ['low','high']:
          for sign in ['negative','positive']:
            base=out/'runs'/(prefix+mode+'_base');shifted=out/'runs'/(prefix+mode+'_'+sign)
            for bead in cell['outputs']:
                row[f'Q_{mode}_{sign}_b{bead}']=None;row[f'valid_{mode}_{sign}_b{bead}']=False
            if not all((p/'complete.json').exists() for p in [base,shifted]):continue
            cfg=load_configuration(out/'tasks'/(prefix+mode+'_base.json'));shift=(min if sign=='negative' else max)(cell['protocol']['phase']['shifts'])
            result=phase_quality(base,shifted,cfg,cell['protocol'],shift)
            write(shifted/'phase_response.json',result)
            for bead in cell['outputs']:
                r=result[str(bead)];row[f'Q_{mode}_{sign}_b{bead}']=r.get('following_quality',0.);row[f'valid_{mode}_{sign}_b{bead}']=r['status']=='ok'
        per.append(row)
    if not per:print('No complete cycle trajectories to report');return
    with (out/'per_repeat.csv').open('w',newline='') as f:
        keys=sorted(set().union(*(r.keys() for r in per)));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(per)
    summary=[]
    for cell in m['cells']:
        rows=[r for r in per if r['cell']==cell['id']];s={k:cell[k] for k in ['id','model','value','control_fraction']};s['completed_repeats']=len(rows);s['expected_repeats']=m['runs']
        for k in keys:
            if k in ['cell','model','value','control_fraction','repeat']:continue
            values=[float(r[k]) for r in rows if r.get(k) is not None];s[k]=float(np.mean(values)) if values else None;s[k+'_n']=len(values);s[k+'_sem']=float(np.std(values,ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
        summary.append(s)
    write(out/'summary.json',summary)
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for model in sorted(set(s['model'] for s in summary)):
      for frac in sorted(set(s['control_fraction'] for s in summary)):
        rows=sorted([s for s in summary if s['model']==model and s['control_fraction']==frac and s['completed_repeats']==m['runs']],key=lambda s:s['value'])
        for ax,mode in zip(axes,['on','off']):
            rows2=[r for r in rows if r['retention_'+mode] is not None]
            ax.errorbar([r['value'] for r in rows2],[r['retention_'+mode] for r in rows2],yerr=[r['retention_'+mode+'_sem'] or 0 for r in rows2],marker='o',label=f'{model}, Fc/high={frac:g}')
            ax.set(xlabel=m['mode']+' parameter',ylabel=mode.upper()+' joint window retention',ylim=(-.02,1.02));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'retention.png',dpi=160);plt.close(fig)
    outputs=m['cells'][0]['outputs']
    fig,axes=plt.subplots(1,len(outputs),figsize=(6*len(outputs),4),squeeze=False)
    for ax,b in zip(axes[0],outputs):
        for mode in ['low','high']:
            for sign in ['negative','positive']:
                key=f'Q_{mode}_{sign}_b{b}'
                rows=[s for s in summary if s.get(key+'_n')==m['runs']]
                ax.errorbar([s['id'] for s in rows],[s[key] for s in rows],yerr=[s[key+'_sem'] or 0 for s in rows],marker='o',label=mode+' '+sign)
        ax.set(title=f'Bead {b}',ylabel='Following quality Q',ylim=(-.02,1.02));ax.tick_params(axis='x',rotation=90);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'phase_following.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,len(outputs),figsize=(6*len(outputs),8),squeeze=False)
    rows=[s for s in summary if s['completed_repeats']==m['runs']]
    for col,b in enumerate(outputs):
        for row,state in enumerate(['on','off']):
            ax=axes[row,col];bottom=np.zeros(len(rows))
            for regime in ['locked','slipping','unlocked_no_confirmed_slip','invalid']:
                heights=np.array([s[f'regime_{regime}_{state}_b{b}'] or 0 for s in rows])
                ax.bar([s['id'] for s in rows],heights,bottom=bottom,label=regime);bottom+=heights
            ax.set(title=f'Bead {b}: {state.upper()}',ylabel='Fraction of windows',ylim=(0,1.02));ax.tick_params(axis='x',rotation=90)
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'regimes.png',dpi=160);plt.close(fig)
    print(f'Reported {len(per)} completed cycle repeats. Partial cells are excluded from retention.png.')

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('plan');q.add_argument('--source',required=True);q.add_argument('--protocol');q.add_argument('--out',required=True)
    q.add_argument('--mode',choices=['common','detuning','mobility'],default='common');q.add_argument('--values',type=float,nargs='+',default=[.96,.98,1.,1.02,1.04]);q.add_argument('--control-fractions',type=float,nargs='+',default=[.6,.8,1.]);q.add_argument('--models',nargs='+',choices=['oseen','rotne_prager','blake','r3_test'],default=['oseen','rotne_prager'])
    q.add_argument('--wall-height',type=float,default=5.);q.add_argument('--r3-reference',type=float,default=3.);q.add_argument('--runs',type=int,default=10);q.add_argument('--seed',type=int,default=1952500000);q.add_argument('--settle',type=float,default=20.);q.add_argument('--beat-periods',type=float,default=3.);q.add_argument('--smoke',action='store_true');q.add_argument('--cycles-only',action='store_true');q.set_defaults(func=plan)
    q=sub.add_parser('run');q.add_argument('--out',required=True);q.add_argument('--cores',type=int,default=10);q.add_argument('--exe',default=str(ROOT/'src/rowers_events'));q.set_defaults(func=run)
    q=sub.add_parser('worker');q.add_argument('--task',type=Path,required=True);q.add_argument('--exe',required=True);q.set_defaults(func=lambda a:execute(a.task,a.exe))
    q=sub.add_parser('report');q.add_argument('--out',required=True);q.set_defaults(func=report)
    q=sub.add_parser('embed');q.add_argument('--out',required=True);q.add_argument('--fit',choices=['settled','all'],default='settled');q.add_argument('--landmarks',type=int,default=800);q.add_argument('--samples-per-run',type=int,default=300);q.add_argument('--seed',type=int,default=42)
    from .embedding import embed
    q.set_defaults(func=embed)
    a=p.parse_args();a.func(a)
