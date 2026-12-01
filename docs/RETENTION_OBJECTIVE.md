# Sustained switching retention objective

Select `python rowers.py optimise --objective retention ...`. Existing fast,
full and legacy objectives remain available. There are no C++ changes.

## Definition

For each simulator repeat, compute the unchanged fast score J_fast, then run
one continuous OFF/ON/OFF/ON/OFF sequence. Both outputs and the input are
assessed together. ON requires R >= 0.95, absolute relative frequency mismatch
<= 0.01, and zero slips; OFF requires valid output metrics and R <= 0.30.
The input must be locked in either state. Actual thresholds come from the saved
device protocol, not hardcoded replacements.

J = J_fast - lambda_on * (1 - p_on) - lambda_off * (1 - p_off).

Each block's retention is its passing-window fraction. Average the ON blocks
and OFF blocks separately, then form the penalty. Include the initial OFF
block. Average scores across simulator repeats. Both weights initially equal
1; they are a transparent starting choice, not empirically optimised weights.
With the supplied fast weights the theoretical score ceiling remains 2, but
this is not a calibrated probability or a guaranteed achievable target.

Default training schedule: two cycles, five blocks of length 65; window 10,
stride 1. A window's START must be >= block_start + 20 and its END must be
strictly before the next transition. Thus assessments first end at +30 and
last at +64 (35 per block). Overlapping windows measure occupancy and are not
independent trials. Missing/invalid metrics or missing planned windows fail.
A broken schedule raises an error rather than silently changing denominators.

This rewards occupancy, not a guarantee of uninterrupted operation. A longest
failed-window streak is saved as a diagnostic, not an extra objective term;
window overlap prevents interpreting that streak as an exact physical duration.
Phase interventions, disorder and power gain are NOT newly included in search.
They remain separate validation tasks. Do not compare the new total score
numerically with historical fast scores; compare the saved fast component.

## Files

Modified: rowerlib/cli.py, rowerlib/optimisation.py,
rowerlib/experiments/transistor.py.
New: rowerlib/objectives/retention.py (reuses existing evaluator and cycle
measurements), templates/computing/transistor_retention.json,
tests/test_transistor_retention.py, run_retention_search.py, this document.
The small objective module avoids duplicating the simulation or optimisation.
The helper is optional; it calls the same selectable CLI objective.

## Preparation and execution on the blade

Run from /data/ng589/HydrodynamicCiliaryCoupling. Use the .venv Python.

    work="results/transistor_retention_$(date +%Y%m%d_%H%M%S)"
    .venv/bin/python run_retention_search.py prepare --work "$work"
    printf '%s\n' "$work" > results/retention_latest.txt
    .venv/bin/python -u run_retention_search.py benchmark --work "$work"
    .venv/bin/python -u run_retention_search.py pilot --work "$work"
    .venv/bin/python -u run_retention_search.py search --work "$work" --searches 6 --cores-per-search 5 --runs 5 --iterations 300

Prepare resolves the validated checkpoint from validation_winner/settings.json,
checks its saved hash, loads its search history's bounds and steps, preserves
the reference operating point, and divides the SOURCE dt by 2 exactly once.
If your validation directory differs, pass --validation PATH/settings.json.
It does not use the weaker-input or shifted-phase operating tests as starts.
No existing work/result folder is overwritten. benchmark (zero proposals)
evaluates the start; pilot uses five proposals. Both are independent from the
six production chains, which all start from the same refined geometry.
Use the pilot to inspect score components and runtime before production.

All production chains use simulator seeds 1252500000..1252500004 by default,
with distinct proposal seeds. Common simulator seeds improve score comparison;
independent proposal seeds explore different geometries. These are not six
independent validation ensembles. Reserve fresh simulator seeds for validation.

Six searches use at most 30 workers (6 x min(5 repeats, 5 cores)). A single
search with 5 repeats can use at most 5 workers. On a shared server lower
--searches if other work is consuming cores. Threads are limited to 1 each.

Eight trajectories per repeat: seven of length 100 and one approximately 325.
For these defaults the integrated trajectory duration is about 1.46 times
the stationary fast objective at the SAME dt, plus window-analysis overhead.
Training at half the original dt adds further work. Benchmark on the blade;
this is not a measured runtime prediction. Six 300-proposal searches use up
to 72,240 trajectories, with invalid proposals skipping evaluation.

## Monitor

    work="$(cat results/retention_latest.txt)"
    .venv/bin/python run_retention_search.py status --work "$work"
    tail -f "$work"/chain_*.log

Ctrl+C stops tail only. Do not Ctrl+C the optimisation launcher. In tmux use
Control+B, release, then D to detach. Reattach with tmux attach -t retention.
This helper does not implement resume. Preserve partial best.json checkpoints;
starting from one later is a NEW search, not an exact continuation.

Each chain saves search/best.json, history.json, objective_evaluations.jsonl,
progress.png and parameters.png. New records include fast_score and retention
p_on, p_off, penalty; repeat records include per-block counts/streaks.
The helper writes ranking.json only after all chains finish successfully.
Ranking is on training score, not independent validation.

## Direct CLI (one chain, optional)

    mkdir "$work/manual_chain"
    .venv/bin/python -u rowers.py optimise --objective retention \
      --work "$work/manual_chain" --config "$work/start.json" \
      --protocol "$work/device.json" --search-spec "$work/search.json" \
      --fast-spec "$work/fast.json" --retention-spec "$work/retention.json" \
      --out "$work/manual_chain/search" --iterations 300 --runs 5 --cores 5 \
      --seed 1252500000 --proposal-seed 701 --search-temperature 0.05

Use either the helper's production search or this manual alternative.

## After optimisation

Validate finalists on fresh seeds using existing phase, cycles, gating and
validate commands. The default saved device protocol still has the original
validation cycle count; retention training timing is separately embedded in
protocol.retention_cycle_protocol. Since new checkpoints already contain dt/2,
--dt-divisors 1 2 validates at original dt/2 and dt/4. Do not divide again
assuming the checkpoint still contains the original dt.

Existing cycle_reliability.json measures all-settled-block success; it is NOT
identical to the new occupancy p_on/p_off. Keep both when assessing finalists.

## Tests and limits

The included tests use synthetic trajectories to exercise real phase analysis,
CLI dispatch and checkpointing, plus synthetic metric cases for retention.
They are software checks, not hydrodynamic validation or proof of better devices.
The blade benchmark and subsequent independent validation remain necessary.
