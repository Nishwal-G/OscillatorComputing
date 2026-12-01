#!/usr/bin/env python3
"""Fixed-phase eventlab experiments and saved-run diagnostics; Python 3.9+."""
import argparse, csv, hashlib, json
from copy import deepcopy
from pathlib import Path
import numpy as np
TAU=2*np.pi

def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(p,rows):
    if not rows:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def wrap(x):return (np.asarray(x)+np.pi)%TAU-np.pi
def relative(t,drives):
    return wrap(TAU*np.asarray(t)*(1/drives[1]['period']-1/drives[0]['period'])+drives[1]['phase']-drives[0]['phase'])
def bins(phi,n):return np.minimum(((wrap(phi)+np.pi)/TAU*n).astype(int),n-1)
def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

def plan(a):
    from rowerlib.simulation import load_configuration
    from rowerlib.objectives.device import check_source,cycle_config,stationary_config
    old=Path(a.previous).resolve();m=read(old/'plan.json');source=Path(m['source'])
    if not source.is_file() or sha(source)!=m['source_sha256']:raise ValueError('Missing/changed validated source: '+str(source))
    cfg=load_configuration(source)
    baseline=[c for c in m['cells'] if c['value']==0 and c['control_fraction']==1]
    if len(baseline)!=1:raise ValueError('Expected one full-control zero-detuning baseline')
    proto=deepcopy(baseline[0]['protocol']);settle=baseline[0]['settle']
    if a.runs<2 or a.points<4:raise ValueError('Need >=2 repeats and >=4 phases')
    if max(a.seed,m['seed'])<min(a.seed+a.runs,m['seed']+m['runs']):raise ValueError('Seed overlap with previous sweep')
    if a.smoke:
        P=cfg.values['drives'][0]['period'];ds=deepcopy(cfg.values['drives'])
        for d in ds:d['start']=0
        cfg=cfg.updated(drives=ds);settle=5*P
        proto['stationary']={'duration':30*P,'window':[20*P,28*P]}
        proto['phase'].update(time=12*P,pre=[5*P,10*P],post=[20*P,28*P])
        proto['cycles'].update(count=1,block_duration=20*P,window=5*P,stride=P,dwell_windows=2)
    # Absolute relative phases, not offsets from the old control phase.
    original=float(wrap(cfg.values['drives'][1]['phase']-cfg.values['drives'][0]['phase']))
    phases=list(np.linspace(-np.pi,np.pi,a.points,endpoint=False))
    if not any(abs(float(wrap(v-original)))<1e-9 for v in phases):phases.append(original)
    phases=sorted(phases)
    check_source(cfg,proto)
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False);(out/'tasks').mkdir()
    cells=[];jobs=[]
    for index,phi in enumerate(phases,1):
        label=f'cell_{index:03d}';ds=deepcopy(cfg.values['drives'])
        ds[1]['period']=ds[0]['period'];ds[1]['phase']=float(ds[0]['phase']+phi)
        base=cfg.updated(drives=ds);check_source(base,proto)
        cells.append(dict(id=label,model='saved',value=float(phi),control_fraction=1.,protocol=deepcopy(proto),settle=settle,outputs=base.targets('output'),input=base.targets('input')[0]))
        for rep in range(a.runs):
            current=base.updated(seed=a.seed+rep);cy,blocks=cycle_config(current,proto)
            modes=[('cycles',cy,blocks)]
            if not a.cycles_only:
                high=proto['control_ratio']*ds[0]['amplitude']
                for mode,amp in [('low',0.),('high',high)]:
                    for suffix,shift in [('base',0.),('negative',min(proto['phase']['shifts'])),('positive',max(proto['phase']['shifts']))]:
                        cc=stationary_config(current,proto,amp,shift=shift)
                        modes.append((mode+'_'+suffix,cc,[dict(index=0,start=proto['stationary']['window'][0],stop=cc.values['total_time']-2*ds[0]['period'],on=mode=='high')]))
            for mode,conf,blocks in modes:
                job=f'{label}_r{rep:03d}_{mode}';jobs.append(job)
                write(out/'tasks'/(job+'.json'),dict(id=job,cell=label,repeat=rep,mode=mode,model='saved',configuration=conf.values,blocks=blocks,protocol=deepcopy(proto),settle=settle if mode=='cycles' else 0.,r3_reference=3.))
    manifest=dict(version=1,source=str(source),source_sha256=sha(source),mode='fixed_phase',smoke=a.smoke,runs=a.runs,seed=a.seed,cells=cells,jobs=jobs,
                  note='value is absolute control-minus-input phase in radians. Frequencies matched; phase interventions shift INPUT only, so relative phase changes by minus the intervention.')
    manifest['task_sha256']={j:sha(out/'tasks'/(j+'.json')) for j in jobs}
    write(out/'plan.json',manifest);write(out/'source.json',read(source))
    write(out/'phase_design.json',dict(previous=str(old),source_phase=original,phases=phases,cycles_only=a.cycles_only,smoke=a.smoke,
        block_duration=proto['cycles']['block_duration'],phase_post=proto['phase']['post'],settle=settle,
        note='Production durations inherited from previous matched-clock baseline. Geometry, dt and feedback interval preserved. Independent seeds; same seed matched across phases.'))
    steps=sum(int(read(out/'tasks'/(j+'.json'))['configuration']['total_time']/read(out/'tasks'/(j+'.json'))['configuration']['dt']) for j in jobs)
    print(f'Prepared {len(phases)} phases, {len(jobs)} trajectories; approximately {steps:,} integration steps.\n{out}')

def retention(a):
    root=Path(a.out);m=read(root/'plan.json');dest=root/'phase_tests';dest.mkdir(exist_ok=True)
    if a.bins<4:raise ValueError('Need >=4 phase bins')
    records=[];spans=[];missing=[]
    for job in m['jobs']:
        if not job.endswith('_cycles'):continue
        folder=root/'runs'/job
        if not (folder/'complete.json').exists():missing.append(job);continue
        task=read(root/'tasks'/(job+'.json'));cell=next(c for c in m['cells'] if c['id']==task['cell']);ds=task['configuration']['drives']
        rows=read(folder/'windows.json');groups={}
        for r in rows:
            # One copy of joint result per window, not seven copies across beads.
            if r['bead']!=cell['input']:continue
            mid=(r['start']+r['stop'])/2;phi=float(relative(mid,ds));k=int(bins(phi,a.bins))
            span=abs(TAU*(1/ds[1]['period']-1/ds[0]['period'])*(r['stop']-r['start']))
            spans.append(span);key=(bool(r['on']),k)
            good,total=groups.setdefault(key,[0,0]);groups[key]=[good+int(r['joint_pass']),total+1]
        for (on,k),(good,total) in groups.items():
            records.append(dict(cell=cell['id'],value=cell['value'],repeat=task['repeat'],state='ON' if on else 'OFF',bin=k,phase=-np.pi+(k+.5)*TAU/a.bins,passing_windows=good,windows=total,retention=good/total))
    if not records:raise ValueError('No completed cycle runs')
    summary=[]
    for key in dict.fromkeys((r['cell'],r['value'],r['state'],r['bin'],r['phase']) for r in records):
        selected=[r for r in records if (r['cell'],r['value'],r['state'],r['bin'],r['phase'])==key];v=[r['retention'] for r in selected]
        summary.append(dict(zip(['cell','value','state','bin','phase'],key),mean=float(np.mean(v)),sem=float(np.std(v,ddof=1)/np.sqrt(len(v))) if len(v)>1 else None,repeats=len(v),windows=sum(r['windows'] for r in selected)))
    table(dest/'retention_phase_per_repeat.csv',records);table(dest/'retention_phase_summary.csv',summary)
    plt=plotting();fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,state in zip(axes,['ON','OFF']):
        for c in m['cells']:
            rs=sorted([r for r in summary if r['cell']==c['id'] and r['state']==state],key=lambda x:x['phase'])
            ax.errorbar([r['phase'] for r in rs],[r['mean'] for r in rs],yerr=[r['sem'] or 0 for r in rs],marker='o',ms=3,label=f"{c['value']:+g}")
        ax.set(title=state+' joint retention',xlabel='Drive phase at window midpoint (rad)',ylabel='Passing fraction of assessed windows',ylim=(-.02,1.02));ax.grid(alpha=.2)
    axes[0].legend(title='Phase (fixed) or detuning',fontsize=7);fig.tight_layout();fig.savefig(dest/'retention_vs_phase.png',dpi=160);plt.close(fig)
    write(dest/'retention_notes.json',dict(missing=missing,max_phase_swept_per_window=max(spans),bin_width=TAU/a.bins,
          note='Full-window success is assigned to midpoint phase; NOT instantaneous locking probability. Detuned windows span a range of phase, potentially several bins. SEM uses repeat means; overlapping windows are correlated. Invalid windows count as failures. Unvisited bins omitted.'))
    print('Saved',dest/'retention_vs_phase.png','; maximum phase span per window:',max(spans),'rad')

def choose_events(events,task,outputs,pad,max_events,include_training):
    if task['repeat']%2==0 and not include_training:return []
    candidates=sorted([e for e in events if e['reference']=='clock' and int(e['bead']) in outputs],key=lambda e:float(e['time']))
    chosen=[]
    for e in candidates:
        t=float(e['time']);b=next((b for b in task['blocks'] if b['on'] and b['start']+task['settle']<=t-pad and t+pad<b['stop']),None)
        if b and all(abs(t-float(prev['time']))>=2*pad for prev in chosen):chosen.append(e)
        if len(chosen)>=max_events:break
    return chosen

def traces(a):
    from rowerlib.eventlab.embedding import diffusion_project
    root=Path(a.out);m=read(root/'plan.json');dest=root/'phase_tests'/'slip_traces';dest.mkdir(parents=True,exist_ok=True)
    if a.pad<=0 or a.max_events<1 or a.samples<20:raise ValueError('Positive pad/events and >=20 projection samples required')
    basispath=root/'embedding'/'basis.npz'
    basis=dict(np.load(basispath)) if basispath.exists() else None
    if basis is None:print('No embedding basis: time traces only. Run eventlab.py embed to add projections.')
    plt=plotting();catalog=[]
    for cell in m['cells']:
        count=0
        for job in m['jobs']:
            if not job.startswith(cell['id']+'_') or not job.endswith('_cycles'):continue
            folder=root/'runs'/job
            if not (folder/'complete.json').exists():continue
            task=read(root/'tasks'/(job+'.json'))
            with (folder/'slip_events.csv').open() as f:events=list(csv.DictReader(f))
            selected=choose_events(events,task,cell['outputs'],a.pad,a.max_events-count,a.include_training)
            if not selected:continue
            z=np.load(folder/'event_phases.npz');time=z['time'];phase=z['phase'];clock=z['clock'];ds=task['configuration']['drives']
            for event in selected:
                centre=float(event['time']);idx=np.flatnonzero((time>=centre-a.pad)&(time<=centre+a.pad));t=time[idx];p=phase[idx];cl=clock[idx]
                lag=p-cl[:,None];name=f"{cell['id']}_{count+1:02d}_{job}_b{event['bead']}";nearest=np.argmin(abs(t-centre))
                fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
                for b in range(p.shape[1]):
                    axes[0].plot(t-centre,(lag[:,b]-lag[nearest,b])/TAU,lw=1,label=f'bead {b}')
                    rel=p[:,b]-p[:,cell['input']];axes[1].plot(t-centre,(rel-rel[nearest])/TAU,lw=1)
                axes[2].plot(t-centre,relative(t,ds),color='black');axes[2].set_ylabel('Drive phase (rad)');axes[2].set_xlabel('Time relative to selected slip confirmation')
                axes[0].set_ylabel('Clock lag change / 2pi');axes[1].set_ylabel('Input-bead lag change / 2pi');axes[0].legend(ncol=7,fontsize=8)
                for ax in axes:ax.axvline(0,color='red',ls='--');ax.grid(alpha=.2)
                fig.suptitle(f'{job}; value={cell["value"]:+g}; ON only; selected bead {event["bead"]}; offsets zeroed at confirmation')
                fig.tight_layout();fig.savefig(dest/(name+'_time.png'),dpi=150);plt.close(fig)
                np.savez_compressed(dest/(name+'_excerpt.npz'),time=t,phase=p,clock=cl,relative_drive_phase=relative(t,ds),confirmation_time=centre)
                local=[dict(time=float(e['time']),relative_time=float(e['time'])-centre,bead=int(e['bead']),reference=e['reference'],direction=int(e['direction'])) for e in events if abs(float(e['time'])-centre)<=a.pad]
                table(dest/(name+'_events.csv'),local)
                if basis is not None:
                    good=idx[np.all(np.isfinite(phase[idx]),axis=1)];good=good[np.linspace(0,len(good)-1,min(a.samples,len(good))).astype(int)] if len(good) else good
                    if len(good)>=3:
                        l=phase[good]-clock[good,None];x=np.concatenate([np.cos(l),np.sin(l)],axis=1)
                        pc=(x-basis['pca_centre'])@basis['pca_axes'].T
                        dc=diffusion_project(x,basis['landmarks'],basis['epsilon'],basis['q'],basis['eigenfunctions'])
                        fig,axes=plt.subplots(1,2,figsize=(11,4));tt=time[good]-centre
                        for ax,y,title in zip(axes,[pc,dc],['PCA','Diffusion']):
                            ax.plot(y[:,0],y[:,1],lw=.4,color='grey',alpha=.6)
                            sc=ax.scatter(y[:,0],y[:,1],c=tt,s=8,cmap='coolwarm',vmin=-a.pad,vmax=a.pad)
                            ax.scatter(*y[0,:2],marker='s',c='black',label='start');ax.scatter(*y[np.argmin(abs(tt)),:2],marker='*',s=100,c='black',label='confirmation')
                            ax.set(title=title+'; existing basis',xlabel='Coordinate 1',ylabel='Coordinate 2');ax.legend(fontsize=7);fig.colorbar(sc,ax=ax,label='Time relative to confirmation')
                        fig.tight_layout();fig.savefig(dest/(name+'_embedding.png'),dpi=160);plt.close(fig)
                        table(dest/(name+'_projection.csv'),[dict(time=float(ti),relative_time=float(ti-centre),PC1=float(pv[0]),PC2=float(pv[1]),DC1=float(dv[0]),DC2=float(dv[1])) for ti,pv,dv in zip(time[good],pc,dc)])
                catalog.append(dict(cell=cell['id'],value=cell['value'],job=job,repeat=task['repeat'],bead=int(event['bead']),confirmation_time=centre,pad=a.pad,figure=name+'_time.png'))
                count+=1
            z.close()
            if count>=a.max_events:break
    table(dest/'selected_events.csv',catalog)
    write(dest/'selection.json',dict(selected=len(catalog),max_per_cell=a.max_events,pad=a.pad,held_out_only=not a.include_training,
        basis_sha256=sha(basispath) if basis is not None else None,note='Earliest non-overlapping qualifying clock-output confirmations, ordered by cell/repeat/time. Entire excerpt lies in settled ON. Not representative sampling or proof of causal bead order. No events in a cell is not proof of locking. Projection uses existing basis and dense local phase samples, not sparse overview coordinates.'))
    print('Saved',len(catalog),'ON slip excerpts to',dest)

def fixed_report(a):
    root=Path(a.out);m=read(root/'plan.json');rs=sorted(read(root/'summary.json'),key=lambda r:r['value']);rs=[r for r in rs if r['completed_repeats']==m['runs']]
    if m['mode']!='fixed_phase':raise ValueError('Expected fixed-phase experiment')
    if not rs:raise ValueError('No complete cells')
    plt=plotting();dest=root/'phase_tests';dest.mkdir(exist_ok=True);fig,axes=plt.subplots(1,3,figsize=(16,4))
    for state in ['on','off']:
        k='retention_'+state;axes[0].errorbar([r['value'] for r in rs],[r[k] for r in rs],yerr=[r[k+'_sem'] or 0 for r in rs],marker='o',label=state.upper())
    axes[0].set_ylabel('Joint window retention')
    for ax,b in zip(axes[1:],m['cells'][0]['outputs']):
        for level in ['low','high']:
            for sign in ['negative','positive']:
                k=f'Q_{level}_{sign}_b{b}';valid=[r for r in rs if r.get(k) is not None and r.get(k+'_n')==m['runs']]
                ax.errorbar([r['value'] for r in valid],[r[k] for r in valid],yerr=[r[k+'_sem'] or 0 for r in valid],marker='o',label=level+' '+sign)
        ax.set_title('Bead '+str(b));ax.set_ylabel('Phase following Q')
    for ax in axes:ax.set_xlabel('Baseline control minus input phase (rad)');ax.set_ylim(-.02,1.02);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(dest/'fixed_phase_summary.png',dpi=160);plt.close(fig);print(dest/'fixed_phase_summary.png')

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    q=s.add_parser('plan');q.add_argument('--previous',required=True);q.add_argument('--out',required=True);q.add_argument('--points',type=int,default=12);q.add_argument('--runs',type=int,default=10);q.add_argument('--seed',type=int,default=1972500000);q.add_argument('--cycles-only',action='store_true');q.add_argument('--smoke',action='store_true');q.set_defaults(func=plan)
    q=s.add_parser('retention');q.add_argument('--out',required=True);q.add_argument('--bins',type=int,default=12);q.set_defaults(func=retention)
    q=s.add_parser('traces');q.add_argument('--out',required=True);q.add_argument('--pad',type=float,default=5.);q.add_argument('--max-events',type=int,default=2);q.add_argument('--samples',type=int,default=1200);q.add_argument('--include-training',action='store_true');q.set_defaults(func=traces)
    q=s.add_parser('report');q.add_argument('--out',required=True);q.set_defaults(func=fixed_report)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()
