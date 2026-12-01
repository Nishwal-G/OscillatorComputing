from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from rowerlib.objectives.retention import retention_score, validate_retention, OBJECTIVE
from rowerlib.cli import main
from rowerlib.optimisation import main as optimise_main
from test_transistor_device import source, protocol, fake_simulate

def metric(r=.99):
    return dict(status='ok',phase_consistency_R=r,relative_frequency_mismatch=0.,slip_candidates_total=0)
def settings():
    return dict(version=1,count=2,block_duration=12.,window=4.,stride=1.,settling_time=2.,weights=dict(on=1.,off=1.))
def ideal():
    blocks=[dict(index=i,start=12*i,stop=12*(i+1),on=bool(i%2)) for i in range(5)]
    windows=[]
    for end in range(4,61):
        on=bool(min((end-1)//12,4)%2)
        windows.append(dict(start=end-4,stop=end,input=metric(),outputs={'5':metric(.99 if on else .1),'6':metric(.99 if on else .1)}))
    return dict(blocks=blocks,windows=windows)
class RetentionTests(unittest.TestCase):
    def score(self,d):return retention_score(d,protocol()['criteria'],settings(),[5,6])
    def test_ideal_and_all_bad(self):
        penalty,r=self.score(ideal());self.assertEqual(penalty,0);self.assertEqual(r['p_on'],1);self.assertEqual(r['p_off'],1)
        d=ideal()
        for row in d['windows']:row['input']['status']='invalid'
        self.assertEqual(self.score(d)[0],2)
    def test_transient_success_is_insufficient(self):
        d=ideal()
        for row in d['windows']:
            if 19 <= row['stop'] < 24:row['outputs']['6']['slip_candidates_total']=1
        penalty,r=self.score(d)
        self.assertGreater(penalty,0);self.assertLess(r['p_on'],1);self.assertEqual(r['p_off'],1)
    def test_missing_windows_and_outputs_fail(self):
        d=ideal();d['windows']=[r for r in d['windows'] if r['stop'] != 20]
        self.assertGreater(self.score(d)[0],0)
        d=ideal()
        for r in d['windows']:r['outputs'].pop('6')
        self.assertEqual(self.score(d)[0],2)
    def test_transients_excluded_and_off_requires_low_R(self):
        d=ideal()
        for row in d['windows']:
            if row['stop']%12 < 6 or row['stop']%12 == 0:row['input']['status']='invalid'
        self.assertEqual(self.score(d)[0],0)
        d=ideal()
        for row in d['windows']:row['outputs']['5']=metric(.99)
        self.assertEqual(self.score(d)[1]['p_off'],0)
    def test_validation_and_equal_state_weighting(self):
        s=settings();validate_retention(s,protocol())
        with self.assertRaises(ValueError):validate_retention({**s,'settling_time':10},protocol())
        d=ideal()
        for row in d['windows']:
            if row['outputs']['5']['phase_consistency_R']>.95:row['input']['status']='invalid'
        self.assertEqual(self.score(d)[0],1)
    def test_unified_cli_checkpoint_and_validation_seed_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);exe=root/'fake';exe.write_text('synthetic only')
            cfg=root/'config.json';cfg.write_text(json.dumps({'configuration':source().values}))
            p=root/'device.json';p.write_text(json.dumps(protocol()))
            s=root/'retention.json';s.write_text(json.dumps(settings()))
            work=root/'work'
            main(['prepare','--work',str(work),'--config',str(cfg),'--protocol',str(p)])
            calls=[]
            def fake(*args,**kwargs):
                calls.append(args[0]);return fake_simulate(*args,**kwargs)
            def launch(command,check):
                with patch.object(sys,'argv',command[1:]):optimise_main()
            with patch('rowerlib.objectives.fast.simulate',side_effect=fake),patch('rowerlib.objectives.device.simulate',side_effect=fake),patch('rowerlib.experiments.transistor.subprocess.run',side_effect=launch):
                main(['optimise','--objective','retention','--work',str(work),'--retention-spec',str(s),'--iterations','0','--runs','1','--exe',str(exe)])
            self.assertEqual(len(calls),8)
            b=json.loads((work/'search/best.json').read_text())
            self.assertEqual(b['protocol']['objective'],OBJECTIVE)
            self.assertAlmostEqual(b['score'],b['fast_score']-b['retention']['penalty'])
            self.assertEqual(b['protocol']['simulations_per_repeat'],8)
            self.assertEqual(b['protocol']['device']['cycles']['count'],1)
            with self.assertRaises(ValueError):main(['phase','--work',str(work),'--seed','145250000','--out',str(root/'bad')])
if __name__=='__main__':unittest.main()
