"""Map planning, held-out controls, real process-pool checkpoints and reports.

Synthetic signals exercise the real phase measurements, not hydrodynamic physics.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'analysis'))
from rowerlib.experiments import transistor_maps as maps
from rowerlib.simulation import Configuration,save_json
from rowerlib.objectives.device import measure
from test_transistor_device import source,protocol,fake_simulate


def settings():
    return {'version':1,'control_amplitudes':[0.,1.5], 'frequency_ratios':[.9,1.1],
            'relative_phases':[-np.pi,0.], 'input_amplitude_ratios':[.5,1.]}


def device():
    p=protocol();p['stationary']['window']=[8.,14.];p['phase']['pre']=[.5,5.5];p['phase']['post']=[8.,14.]
    p['cycles']['window']=5.;p['cycles']['block_duration']=14.
    return p


def synthetic_job(job,p,exe,root,keep):
    cfg=Configuration(deepcopy(job['configuration']))
    folder=Path(root)/'synthetic'/job['id']
    reader=fake_simulate(cfg,exe,folder,keep)
    row,_=measure(reader,cfg,p,p['stationary']['window'])
    return {'job_id':job['id'],'status':'ok','measurements':row,'pid':os.getpid()}


def metric(r=.99):
    return {'status':'ok','phase_consistency_R':r,'relative_frequency_mismatch':0.,'slip_candidates_total':0}


def perfect_records(plan):
    records={}
    for key,job in plan['jobs'].items():
        d=job['configuration']['drives'];on=d[0]['amplitude']>0;gated=on and d[1]['amplitude']>0
        ms={'input':metric() if on else metric(.05),'outputs':{'5':metric(.99 if gated else .05),'6':metric(.99 if gated else .05)},
            'fourier':{'5':{'amplitude':1.},'6':{'amplitude':1.}}}
        records[key]={'job_id':key,'status':'ok','measurements':ms}
    return records


class MapTests(unittest.TestCase):
    def test_axes_physics_and_exact_deduplication(self):
        base=source();p=device();s=settings();plan=maps.build_plan(base,p,s,maps.KINDS,2,999,2)
        for job in plan['jobs'].values():
            c=job['configuration']
            for key in ('reference_x','reference_y','kx_per_bead','angles_deg','temperature'):
                self.assertEqual(c[key],base.values[key])
            self.assertEqual(c['dt'],base.values['dt']/2)
            self.assertIn(c['seed'],[999,1000])
        frequency=plan['maps']['frequency']['cells']
        c=Configuration(plan['jobs'][frequency[-1]['repeats'][0]['driven']]['configuration'])
        self.assertAlmostEqual(c.values['drives'][0]['period'],base.values['drives'][0]['period']/1.1)
        self.assertEqual(c.values['drives'][1]['period'],base.values['drives'][1]['period'])
        for cell in plan['maps']['phase']['cells']:
            if cell['control_amplitude']:
                cfg=plan['jobs'][cell['repeats'][0]['driven']]['configuration']
                a,b=cfg['drives'];self.assertEqual(a['period'],b['period']);self.assertAlmostEqual(b['phase']-a['phase'],cell['x'])
        cells=plan['maps']['amplitude']['cells']
        self.assertEqual(cells[-1]['repeats'][0]['control_only'],cells[-2]['repeats'][0]['control_only'])
        self.assertNotEqual(cells[-1]['repeats'][0]['driven'],cells[-2]['repeats'][0]['driven'])
        phase=plan['maps']['phase']['cells']
        self.assertEqual(phase[0]['repeats'][0]['driven'],phase[1]['repeats'][0]['driven'])
        self.assertLess(len(plan['jobs']),12*2*4)
        self.assertEqual(maps.digest(plan),maps.digest(maps.build_plan(base,p,s,maps.KINDS,2,999,2)))

    def test_joint_gate_invalids_and_failure_counts(self):
        plan=maps.build_plan(source(),device(),settings(),('amplitude',),2,999,1)
        records=perfect_records(plan);summary=maps.summarise(plan,records)['amplitude']['cells']
        self.assertEqual(summary[-1]['joint_gate']['fraction_all'],1.)
        self.assertEqual(summary[0]['joint_on']['fraction_all'],0.)
        cell=plan['maps']['amplitude']['cells'][-1];key=cell['repeats'][0]['driven']
        records[key]['measurements']['outputs']['6']={'status':'invalid_phase_coverage'}
        row=maps.summarise(plan,records)['amplitude']['cells'][-1]
        self.assertEqual(row['joint_on']['fraction_all'],.5)
        self.assertEqual(row['joint_on']['invalid'],1)
        self.assertEqual(row['outputs']['6']['invalid'],1)
        self.assertIsNotNone(row['joint_on']['wilson95_all'])
        del records[key]
        self.assertFalse(maps.summarise(plan,records)['amplitude']['cells'][-1]['complete'])

    def test_process_pool_resume_and_reports(self):
        plan=maps.build_plan(source(),device(),settings(),maps.KINDS,1,999,1)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            records=maps.execute(plan,out,'unused',2,worker=synthetic_job)
            self.assertTrue(all(v['status']=='ok' for v in records.values()))
            self.assertTrue(all(v['pid']!=os.getpid() for v in records.values()))
            resumed=maps.execute(plan,out,'unused',2,worker=synthetic_job)
            self.assertEqual(records,resumed)
            maps.report(plan,records,out/'reports')
            for kind in maps.KINDS:
                self.assertTrue((out/f'reports/{kind}_joint.png').is_file())
                self.assertTrue((out/f'reports/{kind}_output_6.png').is_file())
                self.assertTrue((out/f'reports/{kind}_summary.csv').is_file())
            key=next(iter(records));maps.atomic(out/'jobs'/key/'result.json',{'job_id':key,'status':'error','error':'injected'})
            retry=maps.execute(plan,out,'unused',2,worker=synthetic_job)
            self.assertEqual(retry[key]['status'],'ok')

    def test_cli_plan_resume_identity_and_report_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);config=root/'best.json';spec=root/'maps.json';exe=root/'fake';exe.write_text('fake executable fingerprint')
            save_json(config,{'configuration':source().values,'protocol':{'device':device(),'runs':2}})
            save_json(spec,settings());out=root/'out'
            args=['--config',str(config),'--settings',str(spec),'--out',str(out),'--runs','1','--cores','2','--exe',str(exe)]
            maps.main([*args,'--plan-only']);self.assertFalse(out.exists())
            def execute(plan,out,exe,cores,keep):
                records=perfect_records(plan)
                for k,v in records.items():maps.atomic(Path(out)/'jobs'/k/'result.json',v)
                return records
            with patch.object(maps,'execute',side_effect=execute),patch.object(maps,'report'):
                maps.main(args)
                maps.main([*args,'--resume'])
                with self.assertRaises(ValueError):maps.main([*args,'--resume','--seed','999'])
                with self.assertRaises(ValueError):maps.main([*args,'--resume','--runs','2'])
                maps.main(['--report-only','--out',str(out)])
            self.assertIn('signature',maps.read(out/'plan.json'))
            with self.assertRaises(SystemExit):maps.main([*args,'--plan-only','--seed','123'])

    def test_validation_and_recorded_failure(self):
        s=settings();s['relative_phases']=[-np.pi,np.pi]
        with self.assertRaises(ValueError):maps.validate_settings(s)
        s=settings();s['input_amplitude_ratios']=[0,1]
        with self.assertRaises(ValueError):maps.validate_settings(s)
        plan=maps.build_plan(source(),device(),settings(),('amplitude',),1,999,1)
        job=next(iter(plan['jobs'].values()))
        with tempfile.TemporaryDirectory() as tmp,patch.object(maps,'simulate',side_effect=RuntimeError('engine failed')):
            r=maps.run_job(job,device(),'fake',tmp,False)
            self.assertEqual(r['status'],'error');self.assertIn('engine failed',r['error'])

if __name__=='__main__':unittest.main()
