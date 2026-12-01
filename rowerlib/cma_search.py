"""Population CMA-ES using the unchanged retention evaluator (Python >=3.9).

Each candidate owns an evaluator/audit directory. The main thread alone writes
shared checkpoints. A pending generation and completed candidate records allow
restart after failure without repeating successfully saved candidate evaluations.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import copy
import fcntl
import json
import pickle
import platform
import numpy as np


def atomic_json(path, value):
    from rowerlib.simulation import json_value
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def worker_layout(cores, runs, population):
    if min(cores, runs, population) < 1:
        raise ValueError('cores, runs and population must be positive')
    repeat_workers = min(cores, runs)
    candidate_workers = min(population, max(1, cores // repeat_workers))
    return candidate_workers, repeat_workers


def run_search(space, evaluate, output, identity, *, population=12, budget=300,
               sigma=1.0, seed=20261105, workers=6, resume=False):
    """budget = new candidates; an additional starting-geometry evaluation is saved.

    evaluate(config, unique_folder) returns the pipeline's normal result record.
    Only resume trusted locally generated state.pkl files (pickle is executable).
    """
    import cma
    output = Path(output)
    if budget < 0 or population < 4 or budget % population:
        raise ValueError('Budget must be nonnegative and divisible by population (>=4).')
    if workers < 1 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('workers and sigma must be positive')
    if len(space.initial) < 2 or np.any(space.steps <= 0):
        raise ValueError('CMA-ES needs >=2 coordinates with positive search steps')
    if seed is None or not 1 <= seed < 2**32:
        raise ValueError('Supply a positive proposal seed below 2**32')
    # Never honour a stale search-spec initial override in place of the checkpoint.
    space.configuration(space.initial)
    signature = dict(identity=identity, population=population, budget=budget,
                     sigma=sigma, seed=seed, cma_version=cma.__version__,
                     numpy_version=np.__version__, python=platform.python_version())
    if resume:
        if not (output/'state.pkl').is_file():
            raise ValueError('--resume requires this run\'s state.pkl')
    else:
        output.mkdir(parents=True, exist_ok=False)
    with (output/'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This CMA-ES output is already in use')
        if resume:
            if json.loads((output/'identity.json').read_text()) != signature:
                raise ValueError('Resume settings/code/configuration differ. Use the original command.')
            with (output/'state.pkl').open('rb') as stream:
                state = pickle.load(stream)
            es = state['es']
            np.random.set_state(state['random_state'])
        else:
            # Coordinates measured in old Metropolis proposal-step units.
            es = cma.CMAEvolutionStrategy(np.zeros(len(space.initial)), sigma, {
                'popsize':population, 'seed':seed, 'verbose':-9, 'verb_log':0,
                'bounds':[(space.lo-space.initial)/space.steps,
                          (space.hi-space.initial)/space.steps]})
            state = dict(es=es, generation=0, pending=None, records=[], best=None)
            atomic_json(output/'identity.json', signature)

        def checkpoint():
            state['random_state'] = np.random.get_state()
            tmp = output/'state.pkl.tmp'
            with tmp.open('wb') as stream:
                pickle.dump(state, stream, protocol=4)
            tmp.replace(output/'state.pkl')

        def exports():
            records = sorted(state['records'], key=lambda r:r['candidate_index'])
            history = dict(method='cmaes', base_configuration=space.base.values,
                free_parameters=space.specification, coordinate_labels=space.labels,
                protocol=records[0]['protocol'] if records else {}, settings=signature,
                history=records, best=state['best'])
            atomic_json(output/'history.json', history)
            if state['best'] is not None:
                atomic_json(output/'best.json', state['best'])
            # Rebuild, rather than append, so resume never duplicates observations.
            tmp = output/'objective_evaluations.jsonl.tmp'
            from rowerlib.simulation import json_value
            tmp.write_text(''.join(json.dumps(json_value(r), allow_nan=False)+'\n' for r in records))
            tmp.replace(output/'objective_evaluations.jsonl')
            atomic_json(output/'status.json', dict(generation=state['generation'],
                completed_new_candidates=sum(r['candidate_index']>0 for r in records),
                new_candidate_budget=budget, best_score=None if state['best'] is None else state['best']['score'],
                pending_generation=state['pending'] is not None))

        def compute(index, vector, generation):
            folder = output/'evaluations'/f'{index:06d}'
            cache = folder/'result.json'
            vector = np.asarray(vector)
            if cache.is_file():
                result = json.loads(cache.read_text())
                if result['vector'] != vector.tolist():
                    raise RuntimeError('Candidate cache does not match pending proposal')
                return result
            result = evaluate(space.configuration(vector), folder)
            if result.get('status') != 'ok' or not np.isfinite(result['score']):
                raise RuntimeError('Evaluator returned a failed/nonfinite score')
            result = dict(result, vector=vector.tolist(), candidate_index=index,
                          generation=generation, phase='initial' if index==0 else 'cmaes')
            folder.mkdir(parents=True, exist_ok=True)
            atomic_json(cache, result)
            return result

        def register(result):
            if not any(r['candidate_index']==result['candidate_index'] for r in state['records']):
                state['records'].append(result)
            if state['best'] is None or result['score'] > state['best']['score']:
                state['best'] = result
            checkpoint()
            exports()

        checkpoint()
        if not state['records']:
            print('Evaluating starting geometry (additional to candidate budget)', flush=True)
            register(compute(0, space.initial, 0))
        exports()
        total_generations = budget // population
        while state['generation'] < total_generations:
            if state['pending'] is None:
                stop = es.stop()
                if stop:
                    atomic_json(output/'stop_reason.json', {str(k):str(v) for k,v in stop.items()})
                    print('CMA-ES stopped early: '+str(stop), flush=True)
                    break
                # Box bounds are managed by CMA; geometry constraints use resampling.
                proposals = es.ask()
                rejected = 0
                for i in range(population):
                    while True:
                        vector = space.initial + space.steps*np.asarray(proposals[i])
                        try:
                            space.configuration(vector)
                            break
                        except ValueError:
                            rejected += 1
                            if rejected > 10000:
                                raise RuntimeError('Too many invalid geometries; inspect bounds/step sizes')
                            proposals[i] = es.ask(1)[0]
                state['pending'] = dict(proposals=proposals, rejected=rejected)
                checkpoint()
            generation = state['generation']+1
            proposals = state['pending']['proposals']
            offset = (generation-1)*population+1
            done = {r['candidate_index']:r for r in state['records']}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(compute, offset+i,
                    space.initial+space.steps*np.asarray(z), generation): offset+i
                    for i,z in enumerate(proposals) if offset+i not in done}
                for future in as_completed(futures):
                    result = future.result()  # simulator failures stop; never fake a score
                    register(result)
                    print(f'CMA-ES candidate {result["candidate_index"]}/{budget}: '
                          f'score={result["score"]:.5f}; best={state["best"]["score"]:.5f}', flush=True)
            done = {r['candidate_index']:r for r in state['records']}
            es.tell(proposals, [-done[offset+i]['score'] for i in range(population)])
            state.update(generation=generation, pending=None)
            checkpoint()
            exports()
            print(f'CMA-ES generation {generation}/{total_generations}: '
                  f'best={state["best"]["score"]:.5f}; sigma={es.sigma:.4g}', flush=True)
        from rowerlib.optimisation import plot_history
        plot_history(json.loads((output/'history.json').read_text()), space, output)
        print(f'Finished. Best checkpoint: {output / "best.json"}', flush=True)
        return state['best']


def optimise_cma(args):
    from rowerlib.simulation import load_configuration, ParameterSpace, fingerprint
    from rowerlib.objectives.retention import RetentionDeviceEvaluator
    from rowerlib.objectives.device import check_source
    if not all((args.fast_device, args.fast_spec, args.retention_spec)):
        raise ValueError('CMA-ES currently requires --fast-device, --fast-spec and --retention-spec')
    if any((args.experiment, args.transistor, args.device, args.warm_start)):
        raise ValueError('CMA-ES uses the retention objective; other modes/warm-start are not supported')
    if args.evaluations is None:
        raise ValueError('Use --evaluations for CMA-ES (new candidates, NOT generations)')
    # argparse's default iterations is harmless, but explicit use is rejected in main.
    base = load_configuration(args.config)
    if args.set:
        base = base.updated(**{k:json.loads(v) for k,v in args.set})
    if base.values['seed'] < 0 or base.values['seed']+args.runs > 2**32:
        raise ValueError('Supply a fixed valid simulator seed range')
    specification = json.loads(Path(args.search).read_text())
    if any(not k.startswith(('reference_x[','reference_y[')) for k in specification):
        raise ValueError('CMA-ES retention search is geometry-only')
    # The checkpoint is always the start, even if older search JSON has initial fields.
    specification = copy.deepcopy(specification)
    for settings in specification.values():
        settings.pop('initial', None)
    space = ParameterSpace(base, specification)
    extra = {k:json.loads(Path(v).read_text()) for k,v in
             [('device',args.fast_device),('fast',args.fast_spec),('retention',args.retention_spec)]}
    check_source(base, extra['device'])
    workers, repeats = worker_layout(args.cores, args.runs, args.population)
    # Protocol construction validates all settings before starting simulation work.
    # A temporary directory prevents --plan-only from creating the requested output.
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        probe = RetentionDeviceEvaluator(args.exe, temp, args.runs, repeats, args.start,
            args.keep, hysteresis=args.hysteresis, slip_hysteresis=args.slip_hysteresis, **extra)
        protocol = probe.protocol
    identity = dict(configuration=base.values, search=specification, protocol=protocol,
                    optimiser_sha256=fingerprint(Path(__file__)), keep=args.keep)
    if args.evaluations < 0 or args.population < 4 or args.evaluations % args.population:
        raise ValueError('--evaluations must be nonnegative and divisible by --population (>=4)')
    if args.seed is None or not 1 <= args.seed < 2**32 or not np.isfinite(args.sigma) or args.sigma <= 0:
        raise ValueError('Use a positive proposal --seed and --sigma')
    if len(space.initial)<2 or np.any(space.steps<=0):
        raise ValueError('Need >=2 free coordinates with positive steps')
    count = (args.evaluations+1)*args.runs*protocol['simulations_per_repeat']
    print(f'{args.evaluations} new candidates + 1 baseline; population {args.population}; '
          f'{args.evaluations//args.population} generations.\n'
          f'Up to {count} trajectories; {workers} simultaneous candidates x '
          f'{repeats} repeat workers = {workers*repeats} simulation workers.', flush=True)
    if args.plan_only:
        print('Plan only: no simulations or output directory created.'); return
    def evaluate(config, folder):
        evaluator = RetentionDeviceEvaluator(args.exe, folder, args.runs, repeats, args.start,
            args.keep, hysteresis=args.hysteresis, slip_hysteresis=args.slip_hysteresis, **extra)
        return evaluator.evaluate(config)
    return run_search(space, evaluate, args.out, identity, population=args.population,
        budget=args.evaluations, sigma=args.sigma, seed=args.seed, workers=workers, resume=args.resume)
