# Three transistor maps — run entirely on the blade server

This update adds `rowers.py transistor-maps`. It uses your existing cleaned project,
Python environment, compiled Linux simulator and saved `best.json`. No new optimisation,
C++ compilation or Python dependency is required. All simulation/analysis commands below
run on the blade server. Your Mac is only used to download and transfer the update ZIP.

## 1. Transfer the update (Mac Terminal)

Download `transistor_maps_update.zip` to Downloads, then run:

```bash
scp ~/Downloads/transistor_maps_update.zip ng589@blade1.bss.phy.private.cam.ac.uk:~/
```

This copies only the small update. Do not transfer your 6 GB results folder again.

## 2. Install (server SSH terminal)

Stop other Python jobs that are actively using these source files before installing.
The update replaces the command dispatcher and README, and adds the map module, settings,
tests, guide and run script. It does not delete or overwrite any existing results.

```bash
cd /data/ng589/Chains-of-Oscillators
backup_dir="source_before_maps_$(date +%Y%m%d_%H%M%S)"
mkdir "$backup_dir"
cp rowerlib/cli.py README.md "$backup_dir/"
unzip ~/transistor_maps_update.zip -d /data/ng589/Chains-of-Oscillators
```

If unzip asks to replace `rowerlib/cli.py` and `README.md`, answer `y` for those files.
Alternatively, use `unzip -o` after taking the backup above. For a repeated installation,
back up your modified map settings before accepting replacement.

```bash
source .venv/bin/activate
python rowers.py transistor-maps --help
python -m unittest discover -s tests -p 'test_transistor_maps.py' -v
bash run_transistor_maps.sh plan 4
```

The tests use synthetic signals, not long physical simulations. The plan command checks
settings and prints the exact number of unique simulations without running or writing
anything. It also checks for overlap with the checkpoint's training seeds.

## 3. Small physical test (server)

```bash
bash run_transistor_maps.sh smoke 4
```

This runs all three maps with three points per axis and one repeat, at the full saved
observation duration and dt/2. It writes `results/transistor_device_7/maps_3_smoke/`.
It checks the server build/paths and produces real plots, but one repeat is not a
reliability estimate. The smoke test shares the first full-run seed and is not an
independent validation ensemble. Use a fresh output name if the smoke folder exists.

## 4. Run all three maps (server, inside tmux or the lab scheduler)

If the lab allows direct execution and has allocated 30 cores to you:

```bash
tmux new -s transistor_maps
cd /data/ng589/Chains-of-Oscillators
bash run_transistor_maps.sh all 30 > maps_console.log 2>&1
```

Use your allocated worker count instead of 30. Detach with Ctrl+B, then D. A second
SSH window can inspect `tail -n 30 /data/ng589/Chains-of-Oscillators/maps_console.log`.
Use the lab scheduler instead if required. Workers run different cells concurrently,
so ten repeats per cell does not limit total parallelism to ten workers.

The run script limits BLAS/OpenMP threads to one per worker to avoid oversubscription.
Each worker loads and measures one trajectory; ensure enough RAM for the allocation.
No measured speed-up or wall time is claimed for your server. The plan shows actual
unique work; the progress log shows completed trajectories and elapsed time.

Default input: `results/transistor_device_7/search_fast/best.json`.
Default output: `results/transistor_device_7/maps_3/`.
The script never changes or reoptimises the geometry.

For a different winner/output, use environment variables on the server:

```bash
ROWER_MAP_CONFIG=results/another_search/best.json \
ROWER_MAP_OUT=results/another_maps \
  bash run_transistor_maps.sh all 30
```

Or use the full command:

```bash
python -u rowers.py transistor-maps \
  --config results/transistor_device_7/search_fast/best.json \
  --settings templates/computing/transistor_maps.json \
  --map all --runs 10 --cores 30 --dt-divisor 2 --seed 645250000 \
  --out results/transistor_device_7/maps_3
```

Check the existing dt1/dt2 convergence comparison before interpreting the new maps.
The default divisor 2 is relative to the saved best.json timestep, not an absolute dt.
Output sampling is capped for the fastest clock using the existing routine; this is
not proof of integration or observation-time convergence.

## 5. Resume or replot

To continue an interrupted run, keep the original scientific settings and run:

```bash
bash run_transistor_maps.sh resume 30 > maps_resume.log 2>&1
```

Completed successful trajectories are reused. Missing and failed trajectories are retried
in new attempt folders, preserving earlier failure logs. Invalid phase-coverage measurements
are completed measurements and are not silently rerun until they look successful.
You may change only worker count/location-independent paths, not the numerical experiment,
code fingerprint, executable contents or raw-data retention setting. A changed protocol,
grid, seed range or repeat count requires a new output directory. Resume checks fingerprints.
Increasing repeats from 10 to 50 is a new run, not a compatible resume.

On Ctrl+C, pending work is cancelled and active workers may take time to finish.
Only completed, written checkpoints are guaranteed reusable. A process lock prevents two
jobs from writing the same output at once. It cannot protect against editing source during
a run. Do not start a new run or report in an output currently being written.

To regenerate plots without simulations or an executable:

```bash
python rowers.py transistor-maps --report-only \
  --out results/transistor_device_7/maps_3
```

This refreshes generated reports only. Unfinished cells are grey, not false OFF states.
Do not use the generic `rowers.py report` command for this new map-checkpoint format;
use `transistor-maps --report-only`.

## Grids and held-fixed quantities

All grids are explicit arrays in `templates/computing/transistor_maps.json`. Edit a copy
for a new experiment and pass `--settings` (or `ROWER_MAP_SETTINGS` in the run script).
The y-axis is **absolute control force**, independently of input force.

| Map | x grid | y grid | Fixed quantities |
| --- | --- | --- | --- |
| frequency | 13 ratios from 0.85 to 1.15 | 11 control forces from 0 to 1.5 | Saved input amplitude, control frequency and phase offsets |
| phase | 16 phases from -pi inclusive to pi exclusive | Same control forces | Both frequencies set to saved input frequency; saved input amplitude/phase |
| amplitude | 11 input-force ratios from 0.5 to 1.5 | Same control forces | Saved drive frequencies and phase offsets |

Map 1 changes input-control detuning, not just detuning from an isolated natural frequency.
Map 2 starts independent trajectories at each relative phase, not a history-dependent sweep.
Map 3 varies absolute control independently: it does not force Fc=0.5 Fin. Its plots overlay
Fc=Fin and Fc=0.5 Fin wherever those lines cross the displayed domain. These are amplitude
ratios, not power gains. For multi-bead forcing these would not be total-force comparisons;
the current device checker requires one input and one control bead.

The saved device protocol supplies timing, observation windows and criteria. The protocol
embedded in best.json is preferred. If absent, explicitly supply `--protocol .../device.json`.
All actual configurations, seeds, code hashes and executable hash are saved in plan.json.
The source path is provenance only; resume can work after moving the output and project,
provided the scientific settings and executable contents still match.

## Controls, sharing and number of simulations

For every grid cell and seed we reference four matched cases:

1. Input plus the chosen control.
2. Same input with zero control.
3. Control only, measured against the same input reference clock.
4. Neither drive, measured against that reference clock.

Exact configuration/seed duplicates are executed once and referenced by multiple cells.
An inactive control's irrelevant phase is normalised for this purpose; input reference
phase/frequency is never discarded. Input-absent cases can be shared across input-amplitude
values, but not across differing reference clocks. There is no sharing across independent
repeat seeds. Shared baselines induce correlations between grid cells; they must not be
counted as additional independent trials. The exact total is printed by `--plan-only`.

## What each figure means

For each map, `<map>_joint.png` contains three panels:

- **Joint ON:** input and all output beads pass the locking criteria in the driven case.
- **Joint gating:** joint ON, input remains locked at zero control, and every output
  has R <= off_max in zero-control, control-only and neither cases.
- **Input locked:** input alone meets its locking criteria in the driven case.

These use successes / all requested repeats. Completed invalid/failed cases are counted
as unsuccessful; invalid counts and valid-only fractions are also retained. A cell with
uncompleted work is masked instead of being classified from a partial ensemble.

`<map>_output_5.png` and `_output_6.png` show driven coherence, zero-control coherence,
control-only coherence, relative frequency mismatch, slip count and Fourier displacement.
These continuous means include only valid contributing measurements; inspect n/SEM in CSV.
The accompanying `_gating.png` plots show per-output locking/all-repeat, paired coherence
difference and paired normalised contrast. Different metrics may have different valid counts.

`summary.json` and the CSVs include:

- conditional and all-repeat fractions and their Wilson 95% intervals;
- valid, invalid, total and successful repeat counts;
- mean/SEM of each continuous quantity;
- separate coherence/frequency/slip failure counts (these overlap and should not be summed).

Defaults remain R>=0.95, relative frequency error<=0.01 and zero phase slips for ON;
off_max is 0.3. These are operational definitions, not universal constants. The strict
joint-gating map can be dark even where joint ON is high: inspect the off/leakage/input
panels to identify why. No threshold or objective was relaxed to make the maps look good.
The maps measure stationary locking/gating, not causal phase following, switching times,
noise robustness, power gain or cascaded operation. Those remain separate experiments.

## Output files

```text
maps_3/
  plan.json                    complete frozen design and fingerprints
  progress.json                checkpoint counts and elapsed time
  jobs/<configuration-hash>/
    result.json                reusable measurements or explicit failure
    attempt_<id>/              actual configuration; retained raw data if --keep
  reports/
    summary.json
    frequency_joint.png
    frequency_output_5.png
    frequency_output_6.png
    frequency_output_5_gating.png
    frequency_output_6_gating.png
    frequency_summary.csv
    phase_...                  same outputs for relative phase
    amplitude_...              same outputs for input force
```

Raw trajectories are removed after loading unless `--keep` is requested. Every job's
configuration is retained. Engine failures retain their raw folder/log; an error during
subsequent analysis may occur after successful raw-output cleanup. Use --keep if you need
all raw trajectories for later investigations, bearing in mind disk and memory demands.

## Download plots later (Mac Terminal)

```bash
scp -r ng589@blade1.bss.phy.private.cam.ac.uk:/data/ng589/Chains-of-Oscillators/results/transistor_device_7/maps_3/reports ~/Downloads/transistor_map_reports
open ~/Downloads/transistor_map_reports
```

## Testing scope

The included focused tests cover grid construction, fixed geometry/physics, independent
control amplitude, equal-frequency phase maps, matched seeds, exact control reuse, joint
metrics/invalid handling, spawned process execution, cached resume, failed-job retry,
report generation and CLI fingerprint/seed guards. They use synthetic trajectories with
the real phase-analysis code. The small physical smoke run on your blade is still needed;
this environment does not have a built simulator/Eigen for a physical integration test.

Regression checks for this update: 55 tests ran, 54 passed and one existing physical
simulator integration test was skipped because this environment lacks the compiled
engine/Eigen. No server simulations or physical results are claimed by these tests.
