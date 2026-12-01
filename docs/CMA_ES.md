# CMA-ES retention search

Adds `rowers.py optimise-advanced --method cmaes`. Existing Metropolis, Bayesian,
objective, simulator and validation functionality is preserved. This version
supports the geometry-only retention objective. The unified `rowers.py optimise`
suite remains unchanged; use optimise-advanced or the helper below for CMA-ES.

## Installation (after the current Bayesian job finishes)

On your Mac, download transistor_cmaes_update.zip into Downloads, then:

```bash
scp ~/Downloads/transistor_cmaes_update.zip ng589@blade1.bss.phy.private.cam.ac.uk:~/
ssh ng589@blade1.bss.phy.private.cam.ac.uk
```

Run the remaining commands ON THE BLADE, not on your Mac:

```bash
unzip -o ~/transistor_cmaes_update.zip -d ~/
cd /data/ng589/HydrodynamicCiliaryCoupling/ && \
.venv/bin/python ~/cma_update/install.py --root "$PWD"
.venv/bin/python -m pip install -r requirements-cma.txt
.venv/bin/python -m unittest discover -s tests -p 'test_cma_search.py' -v
```

The installer backs up changed source, checks expected file hashes, and refuses
unknown local versions before copying anything. If it refuses, send its message
and the named files; do not force replacement. Results are never overwritten.
Tests use synthetic scores/trajectories, not a physical rower simulation.

## Plan and launch

```bash
cd /data/ng589/HydrodynamicCiliaryCoupling/
work="results/transistor_retention_20261102_204218"
.venv/bin/python run_cma_retention.py plan --work "$work" --cores 30
```

The helper chooses ranking.json's first checkpoint from the retention Metropolis
search. This deliberately uses the same starting geometry as the Bayesian test.
To start from the Bayesian result instead, supply `--config PATH/TO/best.json`
to plan, search and resume, and use a separate output. That answers a different
question (further refinement, not a same-start comparison).

```bash
tmux new -s cma_retention
cd /data/ng589/HydrodynamicCiliaryCoupling/
work="results/transistor_retention_20261102_204218"
.venv/bin/python -u run_cma_retention.py search \
  --work "$work" --evaluations 300 --population 12 \
  --runs 5 --cores 30 --sigma 1.0 --proposal-seed 20261105
```

Detach with Control+B, release, then D. There is no need to activate the venv
because the interpreter is specified explicitly. Do not launch while another
30-worker search is still using your allocated CPUs.

## Meaning of the budget

- 300 NEW candidate evaluations, plus one evaluation of the starting geometry.
- 12 candidates per generation: at most 25 completed generations.
- 5 repeats per candidate; 8 trajectories per repeat with the current protocol.
- At most 12,040 trajectories, unless CMA-ES stops early.
- Six candidates at once, each with five repeat workers: at most 30 simulation
  workers. An individual repeat runs its eight trajectories sequentially.
- Worker counts are capped by floor(cores/min(cores,runs)); unused remainder
  cores are not oversubscribed. The helper sets numerical-library thread limits.

The objective is unchanged: fast score minus ON and OFF retention penalties.
The helper reads the original training seed from preparation.json and leaves the
checkpoint's timestep and drive settings unchanged. No timestep refinement is
applied. Search-spec `initial` fields are ignored so the supplied checkpoint
really is the starting geometry. Bounds and steps remain in force.

Coordinates are scaled by the old Metropolis proposal steps. sigma=1 starts
with roughly those movement scales; CMA-ES subsequently learns its covariance
and overall scale. pycma manages box constraints; other invalid geometries are
resampled, with a finite attempt limit. Solver failures stop the run rather than
being silently treated as bad transistor designs. Scores are negated only when
passed to the minimising CMA-ES API. Saved scores retain the usual higher-is-better
meaning. The evaluated starting geometry remains eligible as best throughout.

## Progress, outputs and resume

```bash
work="results/transistor_retention_20261102_204218"
tail -f "$work/cmaes_retention.log"
# Control+C stops tail only.
.venv/bin/python run_cma_retention.py status --work "$work"
```

Default output is WORK/cmaes_retention. Files:

- best.json: ordinary pipeline checkpoint, accepted by existing validation tools.
- history.json: every evaluated geometry, ordered by candidate index.
- objective_evaluations.jsonl: unique saved successful evaluations in the same order.
- progress.png / parameters.png: generated on normal completion.
- status.json: progress and current best after each saved candidate.
- identity.json / state.pkl: provenance and optimiser/resume state.
- evaluations/000000/result.json: baseline; subsequent folders hold candidates.
- Per-candidate audits and failed raw simulation files remain in evaluations/.
  Successful raw simulations are removed by the existing evaluator unless --keep
  is used through optimise-advanced.

After an interruption, inside tmux, repeat the original command with `resume`
in place of `search`. All options/settings must match except --cores, which may
change. A file lock prevents two searches writing the same output. Resume reuses
saved candidate results, including a partly completed generation; a candidate
interrupted before its result was saved is rerun. Failed attempts remain for
inspection. Do not modify or delete result/checkpoint files. Only resume locally
trusted state.pkl files: Python pickle is not a safe interchange format.

To rerun finished results from scratch, choose a NEW --out; do not delete the old
search. This release does not extend the budget of a completed run on resume.

## Validation and scientific comparison

Use the existing held-out validation pipeline with the new best.json. Preserve
fresh validation seeds, timestep, drive protocol and repeat counts across methods.
Compare best validated performance against candidate count AND elapsed/core time.
Thirty workers can reduce wall time relative to one five-worker chain; they do
not guarantee fewer simulations or an advantage over six parallel Metropolis
chains. No physical speedup or transistor improvement has been established by
the included synthetic tests. A 12-dimensional covariance has many entries;
300 evaluations may or may not be enough to give an advantage.

Implementation follows pycma's ask/tell interface:
https://cma-es.github.io/apidocs-pycma/cma.evolution_strategy.CMAEvolutionStrategy.html
