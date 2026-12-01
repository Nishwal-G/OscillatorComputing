"""Fast stationary transistor score plus joint sustained switching retention.

One continuous trajectory is added per repeat. Each assessment window must lie
entirely after the settling allowance and before the next transition. Scores
average blocks within each commanded state, then penalise ON and OFF separately.
Overlapping windows measure occupancy, not independent Bernoulli trials.
"""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import numpy as np
from rowerlib.objectives.fast import FastDeviceEvaluator
from rowerlib.objectives.device import cycles, validate_device, check_source
from rowerlib.measurements.transistor import valid, locked
from rowerlib.optimisation import Evaluator
from rowerlib.simulation import fingerprint

OBJECTIVE = 'weak_control_retention_v1'


def validate_retention(s, device):
    if set(s) != {'version','count','block_duration','window','stride','settling_time','weights'} or s['version'] != 1:
        raise ValueError('Unknown/missing retention settings or version')
    if type(s['count']) is not int or s['count'] < 2:
        raise ValueError('Retention requires at least two ON/OFF cycles')
    if not all(np.isfinite(s[k]) for k in ('block_duration','window','stride','settling_time')):
        raise ValueError('Retention timing must be finite')
    if not (0 < s['stride'] <= s['window'] and s['settling_time'] >= 0 and
            s['settling_time'] + s['window'] + s['stride'] < s['block_duration']):
        raise ValueError('Need multiple complete post-settling windows in every block')
    if set(s['weights']) != {'on','off'} or any(not np.isfinite(v) or v <= 0 for v in s['weights'].values()):
        raise ValueError('ON/OFF retention weights must be finite and positive')
    p = cycle_protocol(device, s)
    validate_device(p)


def cycle_protocol(device, s):
    p = deepcopy(device)
    p['cycles'].update({k:s[k] for k in ('count','block_duration','window','stride')})
    return p


def retention_score(data, criteria, s, outputs):
    """Missing/invalid metrics fail; missing planned windows stay in denominator."""
    beads = [str(b) for b in outputs]
    if not beads:
        raise ValueError('Retention requires output beads')
    blocks = data['blocks']
    if len(blocks) != 2*s['count']+1:
        raise ValueError('Incomplete switching schedule')
    origin = blocks[0]['start']
    for i,b in enumerate(blocks):
        if (b['index'] != i or b['on'] != bool(i%2) or
            not np.isclose(b['start'], origin+i*s['block_duration']) or
            not np.isclose(b['stop'], origin+(i+1)*s['block_duration'])):
            raise ValueError('Unexpected switching schedule')
    def key(a,b): return (round(float(a),8),round(float(b),8))
    rows = {}
    for row in data['windows']:
        k = key(row['start'],row['stop'])
        if k in rows: raise ValueError('Duplicate cycle window')
        rows[k] = row
    endpoints = np.arange(origin+s['window'], blocks[-1]['stop']+1e-9, s['stride'])
    reports = []
    for b in blocks:
        ends = [float(t) for t in endpoints if t-s['window'] >= b['start']+s['settling_time']-1e-8 and t < b['stop']-1e-8]
        if not ends: raise ValueError('No eligible retention windows')
        passed = invalid = longest = streak = 0
        for t in ends:
            row = rows.get(key(t-s['window'],t), {})
            inp = row.get('input',{})
            ms = [row.get('outputs',{}).get(bead,{}) for bead in beads]
            good = valid(inp) and all(valid(m) for m in ms)
            invalid += int(not good)
            ok = good and locked(inp,criteria) and all(
                locked(m,criteria) if b['on'] else m['phase_consistency_R'] <= criteria['off_max'] for m in ms)
            passed += int(ok)
            streak = 0 if ok else streak+1
            longest = max(longest,streak)
        reports.append({'block':b['index'],'on':b['on'],'passed':passed,'assessed':len(ends),
            'invalid':invalid,'retention':passed/len(ends),'longest_failed_window_streak':longest})
    on = float(np.mean([b['retention'] for b in reports if b['on']]))
    off = float(np.mean([b['retention'] for b in reports if not b['on']]))
    penalty = s['weights']['on']*(1-on)+s['weights']['off']*(1-off)
    return float(penalty), {'p_on':on,'p_off':off,'penalty':float(penalty),'blocks':reports}


class RetentionDeviceEvaluator(FastDeviceEvaluator):
    def __init__(self,*args,retention,**kwargs):
        super().__init__(*args,**kwargs)
        validate_retention(retention,self.device)
        self.retention = deepcopy(retention)
        self.cycle_device = cycle_protocol(self.device,retention)
        self.protocol.update(objective=OBJECTIVE,retention=self.retention,
            retention_cycle_protocol=self.cycle_device,
            simulations_per_repeat=len(self.fast['fractions'])+3,
            omitted_from_search=['phase_interventions','stiffness_disorder','intermediate_control_only'])
        self.protocol['code_sha256']['retention.py'] = fingerprint(Path(__file__))

    def _replicate(self,config,folder):
        check_source(config,self.cycle_device)
        result = super()._replicate(config,folder)
        result['fast_score'] = result['score']
        data = cycles(config,self.cycle_device,self.executable,folder/'retention_cycles',self.keep)
        penalty, details = retention_score(data,self.device['criteria'],self.retention,config.targets('output'))
        result.update(score=result['fast_score']-penalty,retention=details)
        return result

    def summarise(self,replicates):
        return {**super().summarise(replicates),
            'fast_score':float(np.mean([r['fast_score'] for r in replicates])),
            'retention':{k:float(np.mean([r['retention'][k] for r in replicates])) for k in ('p_on','p_off','penalty')}}

    def evaluate(self,config):
        start = perf_counter()
        result = Evaluator.evaluate(self,config)
        r = result['retention']
        print(f'Retention evaluation finished in {perf_counter()-start:.1f} s: score={result["score"]:.5f}; '
              f'fast={result["fast_score"]:.5f}; ON={r["p_on"]:.3f}; OFF={r["p_off"]:.3f}',flush=True)
        return result
