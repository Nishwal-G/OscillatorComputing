"""Fast synthetic tests: no rower executable or long physical simulations required."""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from rowerlib.cma_search import run_search, worker_layout


class Config:
    def __init__(self,x):self.values={'x':list(x)}

class Space:
    initial=np.array([0.,0.])
    lo=np.array([-4.,-4.]);hi=np.array([4.,4.]);steps=np.ones(2)*.3
    base=Config(initial);specification={};labels=['x','y']
    def configuration(self,x):
        x=np.asarray(x)
        if np.any(x<self.lo) or np.any(x>self.hi):raise ValueError('bounds')
        return Config(x)


def evaluation(config, folder):
    x=np.array(config.values['x'])
    return dict(status='ok',score=-float(np.sum((x-.5)**2)),
        protocol={'objective':'synthetic'},configuration=config.values,score_sem=0.)


class CMATests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.plot=patch('rowerlib.optimisation.plot_history');self.plot.start()
    def tearDown(self):self.plot.stop();self.temp.cleanup()
    def run_case(self,out,**kw):
        return run_search(Space(),kw.pop('evaluate',evaluation),out,{'test':1},
            population=4,budget=kw.pop('budget',12),seed=123,workers=2,**kw)
    def test_budget_sign_bounds_best_and_existing_protection(self):
        out=self.root/'a';best=self.run_case(out,budget=80)
        records=json.loads((out/'history.json').read_text())['history']
        self.assertEqual(len(records),81)
        self.assertEqual(best['score'],max(r['score'] for r in records))
        self.assertGreater(best['score'],-.1)
        for r in records:Space().configuration(r['vector'])
        with self.assertRaises(FileExistsError):self.run_case(out)
        self.assertEqual(len((out/'objective_evaluations.jsonl').read_text().splitlines()),81)
    def test_resume_partial_generation_is_identical_and_uses_cache(self):
        full=self.root/'full';self.run_case(full)
        broken=self.root/'broken';calls=[]
        def failing(c,folder):
            i=int(folder.name);calls.append(i)
            if i==2:raise RuntimeError('synthetic interruption')
            return evaluation(c,folder)
        with self.assertRaises(RuntimeError):self.run_case(broken,evaluate=failing)
        cached={int(p.parent.name) for p in (broken/'evaluations').glob('*/result.json')}
        resumed=[]
        def recorder(c,folder):resumed.append(int(folder.name));return evaluation(c,folder)
        self.run_case(broken,resume=True,evaluate=recorder)
        self.assertFalse(cached.intersection(resumed))
        a=json.loads((full/'history.json').read_text())['history']
        b=json.loads((broken/'history.json').read_text())['history']
        self.assertEqual(a,b)
        def never(*a):raise AssertionError('completed resume reran evaluation')
        self.run_case(broken,resume=True,evaluate=never)
        with self.assertRaises(ValueError):self.run_case(broken,resume=True,budget=16)
    def test_worker_budget_and_concurrency(self):
        self.assertEqual(worker_layout(30,5,12),(6,5))
        self.assertEqual(worker_layout(3,5,12),(1,3))
        for cores in range(1,33):
            a,b=worker_layout(cores,5,12);self.assertLessEqual(a*b,cores)
        lock=threading.Lock();active=0;peak=0
        def tracked(c,folder):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active)
            time.sleep(.01)
            with lock:active-=1
            return evaluation(c,folder)
        self.run_case(self.root/'parallel',evaluate=tracked,budget=4)
        self.assertEqual(peak,2)
    def test_cli_uses_real_retention_evaluator_and_plan_is_read_only(self):
        from test_transistor_device import source, protocol, fake_simulate
        from test_transistor_retention import settings
        from rowerlib.cli import main
        root=self.root
        cfg=source(); v=cfg.values['reference_x'][0]
        # Explicit stale initials must not override the supplied checkpoint.
        spec={'reference_x[0]':{'bounds':[v-1,v+1],'step':.05,'initial':v+.2},
              'reference_y[0]':{'bounds':[-2,2],'step':.05}}
        cfg=cfg.updated(**{'reference_y[0]':0.})
        files={'config':{'configuration':cfg.values},'search':spec,'device':protocol(),
               'retention':settings(), 'fast':json.loads((Path(__file__).resolve().parents[1]/'templates/computing/transistor_fast.json').read_text())}
        for name,data in files.items():(root/(name+'.json')).write_text(json.dumps(data))
        exe=root/'fake';exe.write_text('synthetic executable identity')
        args=['optimise-advanced','--method','cmaes','--config',str(root/'config.json'),
              '--search',str(root/'search.json'),'--fast-device',str(root/'device.json'),
              '--fast-spec',str(root/'fast.json'),'--retention-spec',str(root/'retention.json'),
              '--out',str(root/'cli'),'--exe',str(exe),'--runs','1','--cores','2',
              '--evaluations','4','--population','4','--seed','321']
        main(args+['--plan-only'])
        self.assertFalse((root/'cli').exists())
        with patch('rowerlib.objectives.fast.simulate',side_effect=fake_simulate) as fast, patch('rowerlib.objectives.device.simulate',side_effect=fake_simulate) as cycles:
            main(args)
        self.assertEqual(fast.call_count,35)
        self.assertEqual(cycles.call_count,5)
        h=json.loads((root/'cli/history.json').read_text())
        self.assertEqual(h['history'][0]['configuration']['reference_x'][0],v)
        self.assertEqual(h['protocol']['objective'],'weak_control_retention_v1')
        self.assertEqual(len(h['history']),5)
        for r in h['history']:
            self.assertAlmostEqual(r['score'],r['fast_score']-r['retention']['penalty'])

    def test_zero_budget_and_invalid_budget(self):
        self.run_case(self.root/'zero',budget=0)
        self.assertEqual(len(json.loads((self.root/'zero/history.json').read_text())['history']),1)
        with self.assertRaises(ValueError):self.run_case(self.root/'invalid',budget=5)
        self.assertFalse((self.root/'invalid').exists())

if __name__=='__main__':unittest.main()
