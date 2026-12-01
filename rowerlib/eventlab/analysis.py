"""Reference-crossing phase, relative windings and all-bead window diagnostics."""
import csv
import json
from pathlib import Path
import numpy as np
TAU=2*np.pi

def phase_knots(path,n):
    # Keep every event on disk; for phase, suppress recrossing chatter within a stroke.
    with open(path) as f:rows=list(csv.DictReader(f))
    knots=[]
    for bead in range(n):
        events=sorted((r for r in rows if int(r['bead'])==bead),key=lambda r:float(r['time']))
        forward=[];armed=True
        for r in events:
            if r['event_type']=='stroke_switch' and int(r['direction'])==1:armed=True
            if r['event_type']=='reference_crossing' and int(r['direction'])==1 and armed:
                forward.append(float(r['time']));armed=False
        t=np.array(forward)
        if len(t)>1 and np.any(np.diff(t)<=0):raise ValueError('Non-increasing crossing times')
        knots.append((t,TAU*np.arange(len(t))))
    return knots

def sample_phases(knots,time):
    phases=np.full((len(time),len(knots)),np.nan)
    for i,(t,p) in enumerate(knots):
        if len(t)>=2:
            good=(time>=t[0])&(time<=t[-1]);phases[good,i]=np.interp(time[good],t,p)
    return phases

def slips(time,psi,hysteresis=.2):
    """Completed net windings relative to first phase; confirm beyond 2pi+h.
    This is not an instantaneous frequency excursion or a +/-pi wrapping jump.
    Opposite confirmed windings are retained separately.
    """
    if not len(time):return []
    anchor=float(psi[0]);events=[]
    for t,v in zip(time[1:],psi[1:]):
        while v-anchor>=TAU+hysteresis:
            anchor+=TAU;events.append((float(t),1))
        while v-anchor<=-TAU-hysteresis:
            anchor-=TAU;events.append((float(t),-1))
    return events

def metrics(t,phase,clock,period,criteria):
    if len(t)<3 or not np.all(np.isfinite(phase)):
        return {'valid':False,'R':None,'mismatch':None,'slips':None,'locked':False,'regime':'invalid'}
    psi=phase-clock
    r=float(abs(np.mean(np.exp(1j*psi))))
    mismatch=float(np.polyfit(t-t[0],psi,1)[0]*period/TAU)
    ev=slips(t,psi,criteria['slip_hysteresis']);count=len(ev)
    locked=r>=criteria['on_min'] and abs(mismatch)<=criteria['frequency_tolerance'] and count<=criteria['max_slips']
    regime='locked' if locked else ('slipping' if count else 'unlocked_no_confirmed_slip')
    return {'valid':True,'R':r,'mismatch':mismatch,'slips':count,'locked':bool(locked),'regime':regime}

def analyse(folder,config,protocol,blocks,settle):
    folder=Path(folder);files=list((folder/'raw').rglob('*.events.csv'))
    if len(files)!=1:raise RuntimeError('Expected one .events.csv; rebuild src/rowers_events')
    n=config.n;knots=phase_knots(files[0],n);drive=config.values['drives'][0];period=drive['period']
    end=config.values['total_time'];dt=period/24
    time=np.arange(0,end,dt);phase=sample_phases(knots,time);clock=TAU*time/period+drive['phase']
    np.savez_compressed(folder/'event_phases.npz',time=time,phase=phase,clock=clock)
    with (folder/'cycle_frequencies.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['bead','start','stop','frequency'])
        for i,(t,_) in enumerate(knots):
            for a,b in zip(t[:-1],t[1:]):w.writerow([i,a,b,1/(b-a)])
    # Explicit separation: slips to drive clock versus slips to actual input bead.
    inp=config.targets('input')[0];events=[]
    for i in range(n):
        for name,reference in [('clock',clock),('input_bead',phase[:,inp])]:
            good=np.isfinite(phase[:,i])&np.isfinite(reference)
            indices=np.flatnonzero(good)
            for chunk in np.split(indices,np.where(np.diff(indices)>1)[0]+1):
                if len(chunk)<3:continue
                for t,d in slips(time[chunk],phase[chunk,i]-reference[chunk],protocol['criteria']['slip_hysteresis']):
                    events.append({'time':t,'bead':i,'reference':name,'direction':d})
    with (folder/'slip_events.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['time','bead','reference','direction']);w.writeheader();w.writerows(events)
    rows=[];cy=protocol['cycles'];outputs=config.targets('output')
    for block in blocks:
        # Exclude switch transient, require entire window inside settled block.
        for start in np.arange(block['start']+settle,block['stop']-cy['window']+1e-9,cy['stride']):
            stop=start+cy['window'];mask=(time>=start)&(time<stop)
            ms=[metrics(time[mask],phase[mask,i],clock[mask],period,protocol['criteria']) for i in range(n)]
            joint=ms[inp]['locked'] and all(m['locked'] if block['on'] else m['valid'] and m['R']<=protocol['criteria']['off_max'] for m in [ms[b] for b in outputs])
            for i,m in enumerate(ms):rows.append({'block':block['index'],'on':block['on'],'start':float(start),'stop':float(stop),'bead':i,'joint_pass':bool(joint),**m})
    if not rows:raise ValueError('No assessed windows; increase duration or reduce settling/window')
    (folder/'windows.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    summary={}
    for on,label in [(True,'on'),(False,'off')]:
        selected=[r for r in rows if r['on']==on and r['bead']==inp]
        summary['retention_'+label]=float(np.mean([r['joint_pass'] for r in selected])) if selected else None
    summary['all_windows_pass']=all(r['joint_pass'] for r in rows if r['bead']==inp)
    summary['invalid_windows']=sum(not r['valid'] for r in rows)
    summary['slips_clock']={str(b):sum(e['bead']==b and e['reference']=='clock' for e in events) for b in range(n)}
    (folder/'event_summary.json').write_text(json.dumps(summary,indent=2));return summary

def phase_quality(base,shifted,config,protocol,shift):
    from rowerlib.measurements.transistor import phase_response
    a=np.load(Path(base)/'event_phases.npz');b=np.load(Path(shifted)/'event_phases.npz')
    d=config.values['drives'][0];result={}
    for i in range(config.n):
        # Strip edge NaNs; no extrapolation is introduced.
        x=np.isfinite(a['phase'][:,i]);y=np.isfinite(b['phase'][:,i]);ph=protocol['phase']
        result[str(i)]=phase_response(a['time'][x],a['phase'][x,i],b['time'][y],b['phase'][y,i],d['period'],ph['pre'],ph['post'],shift,d['phase'])
    return result

def plot_trace(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(folder);z=np.load(folder/'event_phases.npz');t=z['time'];p=z['phase']-z['clock'][:,None]
    fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for b in range(p.shape[1]):
        ax[0].plot(t,p[:,b]/TAU,label=str(b),lw=.8)
        ax[1].plot(t,np.angle(np.exp(1j*p[:,b])),lw=.8)
    ax[0].legend(title='Bead',ncol=7);ax[0].set_ylabel('Unwrapped lag / 2pi');ax[1].set_ylabel('Wrapped lag (rad)');ax[1].set_xlabel('Simulation time')
    fig.tight_layout();fig.savefig(folder/'phase_slips.png',dpi=150);plt.close(fig)
