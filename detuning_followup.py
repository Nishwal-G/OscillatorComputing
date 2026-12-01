#!/usr/bin/env python3
"""Additive eventlab follow-up: matched-duration plans and phase-conditioned slips.
Run from the project root. No existing pipeline modules are modified.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
TAU = 2*np.pi

def read(path):
    return json.loads(Path(path).read_text())

def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False))

def table(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def relative_phase(t, drives):
    # Imposed clocks, continued through OFF intervals. OFF control is hypothetical.
    return (TAU*np.asarray(t)*(1/drives[1]['period']-1/drives[0]['period'])
            + drives[1]['phase']-drives[0]['phase'] + np.pi) % TAU - np.pi

def bin_ids(phi, bins):
    return np.minimum(((phi+np.pi)/TAU*bins).astype(int), bins-1)

def exposure(t, valid, lo, hi, drives, bins):
    # Midpoint quadrature on saved phase intervals, clipped exactly at block edges.
    left=np.maximum(t[:-1],lo); right=np.minimum(t[1:],hi)
    good=(right>left)&valid[:-1]&valid[1:]
    mid=(left[good]+right[good])/2
    return np.bincount(bin_ids(relative_phase(mid,drives),bins),
                       weights=right[good]-left[good], minlength=bins)

def matched_protocol(protocol, period, values, settle, beats):
    nonzero=[abs(v) for v in values if v!=0]
    if not nonzero or min(nonzero)<=0 or not np.all(np.isfinite(values)) or min(values)<=-1:
        raise ValueError('Need finite detunings > -1, including at least one nonzero value')
    if beats<=0 or settle<0 or not np.isfinite(beats+settle):
        raise ValueError('Invalid beat count or settling time')
    p=json.loads(json.dumps(protocol)); observation=beats*period/min(nonzero)
    p['cycles']['block_duration']=max(p['cycles']['block_duration'],settle+p['cycles']['window']+observation)
    start=p['phase']['post'][0]
    p['phase']['post'][1]=max(p['phase']['post'][1],start+observation)
    p['stationary']['duration']=max(p['stationary']['duration'],p['phase']['post'][1]+2*period)
    return p

def plan(a):
    from rowerlib.simulation import load_configuration
    old=Path(a.previous).resolve(); m=read(old/'plan.json')
    source=Path(m['source'])
    if not source.is_file():
        raise ValueError('Original validated source is missing: '+str(source))
    if hashlib.sha256(source.read_bytes()).hexdigest()!=m['source_sha256']:
        raise ValueError('Source differs from the previous experiment')
    cfg=load_configuration(source)
    # Use zero-detuning protocol, not one already extended for a beat period.
    baseline=[c for c in m['cells'] if c['value']==0 and c['control_fraction']==1]
    if len(baseline)!=1:
        raise ValueError('Expected one matched-clock, full-control baseline')
    b=baseline[0]; settle=b['settle']; period=cfg.values['drives'][0]['period']
    protocol=matched_protocol(b['protocol'],period,a.values,settle,a.beat_periods)
    if max(m['seed'],a.seed)<min(m['seed']+m['runs'],a.seed+a.runs):
        raise ValueError('Use seeds independent of the previous sweep')
    out=Path(a.out).resolve()
    if out.exists():
        raise ValueError('Output already exists; resume with eventlab.py run instead')
    out.parent.mkdir(parents=True,exist_ok=True)
    protocol_path=out.with_name(out.name+'_protocol.json')
    if protocol_path.exists():
        raise ValueError('Protocol path already exists')
    dump(protocol_path,protocol)
    command=[sys.executable,'eventlab.py','plan','--source',str(source),'--protocol',str(protocol_path),
             '--out',str(out),'--mode','detuning','--values',*[str(v) for v in a.values],
             '--control-fractions','1','--runs',str(a.runs),'--seed',str(a.seed),
             '--settle',str(settle),'--beat-periods',str(a.beat_periods)]
    subprocess.run(command,check=True)
    new=read(out/'plan.json')
    lengths={(c['protocol']['cycles']['block_duration'],tuple(c['protocol']['phase']['post'])) for c in new['cells']}
    if len(lengths)!=1:
        raise RuntimeError('Planner changed observation durations between cells')
    dump(out/'followup_design.json',{'previous':str(old),'values':a.values,'beat_periods':a.beat_periods,
          'smallest_nonzero_detuning':min(abs(x) for x in a.values if x),
          'matched_durations':True,'seed':a.seed,'note':'Longer-duration zero baseline is newly evaluated. Retention windows overlap; repeats are uncertainty units.'})
    print('All cells have identical durations:',lengths)

def analyse(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(a.out).resolve(); m=read(root/'plan.json'); dest=root/'phase_mechanism'; dest.mkdir(exist_ok=True)
    if a.bins<4: raise ValueError('Use at least four phase bins')
    centres=-np.pi+(np.arange(a.bins)+.5)*TAU/a.bins
    rows=[]; event_rows=[]; coverage=[]; missing=[]
    for job in m['jobs']:
        if not job.endswith('_cycles'):continue
        folder=root/'runs'/job
        if not (folder/'complete.json').exists():
            missing.append(job);continue
        task=read(root/'tasks'/(job+'.json')); cell=next(c for c in m['cells'] if c['id']==task['cell'])
        drives=task['configuration']['drives']
        with np.load(folder/'event_phases.npz') as z:
            t=z['time']; phase=z['phase']; clock=z['clock']
        with (folder/'slip_events.csv').open() as f: events=list(csv.DictReader(f))
        for block in task['blocks']:
            lo=block['start']+task['settle']; hi=block['stop']; state='ON' if block['on'] else 'OFF'
            if hi<=lo:continue
            for bead in cell['outputs']:
                for ref in ['clock','input_bead']:
                    reference=clock if ref=='clock' else phase[:,cell['input']]
                    valid=np.isfinite(phase[:,bead])&np.isfinite(reference)
                    exp=exposure(t,valid,lo,hi,drives,a.bins)
                    coverage.append({'job':job,'block':block['index'],'state':state,'bead':bead,'reference':ref,
                                     'possible_time':hi-lo,'valid_time':float(exp.sum())})
                    chosen=[]
                    for e in events:
                        et=float(e['time'])
                        if int(e['bead'])!=bead or e['reference']!=ref or not lo<=et<hi:continue
                        k=np.searchsorted(t,et)
                        if k>=len(t) or not valid[k]:continue
                        phi=float(relative_phase(et,drives)); chosen.append(phi)
                        event_rows.append({'job':job,'cell':cell['id'],'detuning':cell['value'],'repeat':task['repeat'],
                            'block':block['index'],'state':state,'bead':bead,'reference':ref,'time':et,
                            'time_since_switch':et-block['start'],'relative_drive_phase':phi,'direction':int(e['direction'])})
                    counts=np.bincount(bin_ids(np.array(chosen),a.bins),minlength=a.bins)
                    for k in range(a.bins):
                        rows.append({'cell':cell['id'],'detuning':cell['value'],'repeat':task['repeat'],
                            'state':state,'bead':bead,'reference':ref,'bin':k,'phase':float(centres[k]),
                            'events':int(counts[k]),'exposure':float(exp[k])})
    if not rows:raise ValueError('No complete cycle runs with saved events')
    # Combine blocks within each independent repeat before uncertainty estimation.
    grouped={}
    for r in rows:
        key=tuple(r[k] for k in ['cell','detuning','repeat','state','bead','reference','bin','phase'])
        v=grouped.setdefault(key,[0,0.]);v[0]+=r['events'];v[1]+=r['exposure']
    per=[]
    for key,(count,exp) in grouped.items():
        r=dict(zip(['cell','detuning','repeat','state','bead','reference','bin','phase'],key))
        r.update(events=count,exposure=exp,rate=count/exp if exp else None);per.append(r)
    summary=[]
    for key in dict.fromkeys(tuple(r[k] for k in ['cell','detuning','state','bead','reference','bin','phase']) for r in per):
        selected=[r for r in per if tuple(r[k] for k in ['cell','detuning','state','bead','reference','bin','phase'])==key]
        rates=[r['rate'] for r in selected if r['rate'] is not None]
        s=dict(zip(['cell','detuning','state','bead','reference','bin','phase'],key))
        s.update(rate_mean=float(np.mean(rates)) if rates else None,
                 rate_sem=float(np.std(rates,ddof=1)/np.sqrt(len(rates))) if len(rates)>1 else None,
                 contributing_repeats=len(rates),events=sum(r['events'] for r in selected),
                 exposure=sum(r['exposure'] for r in selected));summary.append(s)
    table(dest/'phase_rates_per_repeat.csv',per);table(dest/'phase_rates_summary.csv',summary)
    table(dest/'settled_slip_events.csv',event_rows);table(dest/'coverage.csv',coverage)
    outputs=m['cells'][0]['outputs']
    for ref in ['clock','input_bead']:
        fig,axes=plt.subplots(2,len(outputs),figsize=(6*len(outputs),7),squeeze=False)
        for j,b in enumerate(outputs):
            for i,state in enumerate(['ON','OFF']):
                ax=axes[i,j]
                for c in m['cells']:
                    s=[r for r in summary if r['cell']==c['id'] and r['bead']==b and r['state']==state and r['reference']==ref and r['rate_mean'] is not None]
                    ax.errorbar([r['phase'] for r in s],[r['rate_mean'] for r in s],yerr=[r['rate_sem'] or 0 for r in s],marker='o',ms=3,label=f"delta={c['value']:+g}")
                ax.set(title=f'Bead {b}: {state}',xlabel='Control minus input drive phase (rad)',ylabel='Confirmed slips / simulation time',xlim=(-np.pi,np.pi));ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);fig.suptitle('Settled blocks; repeat SEM; reference: '+ref);fig.tight_layout();fig.savefig(dest/('slip_rate_'+ref+'.png'),dpi=160);plt.close(fig)
    label_embedding(root,dest)
    dump(dest/'analysis_notes.json',{'missing_cycle_runs':missing,'bins':a.bins,'source_plan_sha256':hashlib.sha256((root/'plan.json').read_bytes()).hexdigest(),
        'interpretation':['Rates use valid bead/reference exposure, not raw event totals.',
        'Times are confirmation times of the existing full-trajectory winding detector, not exact slip onset times.',
        'The detector is not restarted at switches. Settling excludes early confirmations, but accumulated lag can originate earlier.',
        'OFF drive phase is an extrapolated clock: the control force is zero.',
        'Zero-detuning only samples one phase bin. Empty bins are unobserved, never zero rate.',
        'Repeated windows/samples are correlated. SEM uses independent repeats.',
        'Relative phase association does not by itself establish causation.']})
    print('Mechanism reports:',dest,'; missing cycle runs:',len(missing))

def label_embedding(root,dest):
    path=root/'embedding'/'coordinates.csv'
    if not path.exists():
        print('No embedding coordinates yet; run eventlab.py embed, then analyse again.');return
    import matplotlib.pyplot as plt
    with path.open() as f: rows=list(csv.DictReader(f))
    cache={}
    for r in rows:
        job=r['job']
        if job not in cache:
            task=read(root/'tasks'/(job+'.json'))
            with (root/'runs'/job/'slip_events.csv').open() as f: ev=list(csv.DictReader(f))
            cell=next(c for c in read(root/'plan.json')['cells'] if c['id']==task['cell'])
            times=np.array([float(e['time']) for e in ev if e['reference']=='clock' and int(e['bead']) in cell['outputs']])
            cache[job]=(task,times)
        task,times=cache[job];t=float(r['time'])
        block=next((b for b in task['blocks'] if b['start']<=t<b['stop']),None)
        r['state']=('ON' if block['on'] else 'OFF') if block else 'outside'
        r['settled']=bool(block and t>=block['start']+task['settle'])
        r['relative_drive_phase']=float(relative_phase(t,task['configuration']['drives']))
        period=task['configuration']['drives'][0]['period']
        r['near_output_slip']=bool(len(times) and np.min(abs(times-t))<=period)
    table(dest/'embedding_labels.csv',rows)
    # Keep train/held-out panels distinct; colour only, do not refit the basis.
    for method,prefix in [('PCA','PC'),('Diffusion','DC')]:
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for i,train in enumerate([True,False]):
            selected=[r for r in rows if (r['training_repeat'].lower()=='true')==train]
            x=[float(r[prefix+'1']) for r in selected];y=[float(r[prefix+'2']) for r in selected]
            colours=[[{'ON':1,'OFF':0,'outside':-1}[r['state']] for r in selected],
                     [r['relative_drive_phase'] for r in selected],[int(r['near_output_slip']) for r in selected]]
            for j,(title,c) in enumerate(zip(['State: 0 OFF / 1 ON','Relative drive phase','Within one input period of output slip'],colours)):
                sc=axes[i,j].scatter(x,y,c=c,s=3,cmap='twilight' if j==1 else 'viridis',vmin=-np.pi if j==1 else 0,vmax=np.pi if j==1 else 1)
                axes[i,j].set(title=title+(' (train)' if train else ' (held out)'),xlabel=prefix+'1',ylabel=prefix+'2');fig.colorbar(sc,ax=axes[i,j])
        fig.tight_layout();fig.savefig(dest/(method.lower()+'_labels.png'),dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('plan');q.add_argument('--previous',required=True);q.add_argument('--out',required=True)
    q.add_argument('--values',type=float,nargs='+',default=[-.005,-.0025,-.001,0,.001,.0025,.005])
    q.add_argument('--beat-periods',type=float,default=3);q.add_argument('--runs',type=int,default=10);q.add_argument('--seed',type=int,default=1962500000);q.set_defaults(func=plan)
    q=sub.add_parser('analyse');q.add_argument('--out',required=True);q.add_argument('--bins',type=int,default=12);q.set_defaults(func=analyse)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()
