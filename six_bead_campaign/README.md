# Six-bead T-junction campaign

These are the original stage commands. For installation and the shorter CLI, see the [repository README](../README.md). Run them from the repository root. It uses the project's existing rowerlib and src/rowers_events. The package carries the physical settings and signed-step, control-only and switching schedules derived from the g025_c05 characterisation. Its own analysis drivers read bead 5. Existing seven-bead scripts and results can coexist.

## Commands

Run these from the project root using bash.

    bash six_bead_campaign/run.sh check
    bash six_bead_campaign/run.sh benchmark
    bash six_bead_campaign/run.sh pilot
    ITERATIONS=1000 bash six_bead_campaign/run.sh search
    bash six_bead_campaign/run.sh select
    bash six_bead_campaign/run.sh reports
    bash six_bead_campaign/run.sh pack

The benchmark reads the original seven-bead phase caches and, where available, the verified archive phases. For a nonstandard archive location pass --old-source PATH and --old-results PATH to benchmark. The latter contains g025_c05/cache. A missing cache file is reported by pathname. The included seven_bead_long_window.csv is an independent calculation using the previous full/response_per_repeat.csv. Its post-step interval is much longer than the search interval. The benchmark command measures the actual short interval and shows even/odd repeat splits. Inspect the minus and plus errors at quarter and half force and the spread between repeat subsets before committing to the heavy run.

The default launches 48 single-threaded chains with one external solver at a time per chain. Two pilot proposals per chain count towards the eventual iteration target. The 1,000-proposal example is 48,000 proposals and at most 576,000 candidate trajectories plus 12 for the baseline. Use the timing printed by the pilot to set the budget. Any greater iteration target continues from the saved state. Use the same source, binary, chain count and output path. A stopped search resumes from each chain's last committed proposal, including its RNG state. Worker count can change. Only one campaign stage can write to the output directory at a time. Use SIX_OUT to choose a fresh directory when changing the scientific settings. PYTHON can point to an alternate working interpreter. TMPDIR can point to node-local temporary storage. Check CPU allocation and disk space on blade before starting. Characterisation keeps compressed phase trajectories for reanalysis. REPORT_WORKERS defaults to 12 to limit memory and disk pressure on long simulations.

## What is being optimised?

Beads 0 and 4 are anchored at (-24,0) and (0,0) with horizontal stroke axes. The starting centres of beads 1,2,3,5 are (-12,0), (0,-24), (0,-12), (12,0). Every stroke starts along x. Bead 2 receives the control drive. Bead 5 is the sole output. See start.json for the exact engine configuration. For each proposal select one free bead, then move its centre or rotate its stroke with equal probability. Translation standard deviation is 1.2 per coordinate. Angle changes have standard deviation 12 degrees, or 45 degrees on 15% of angle proposals. Angles wrap through 360 degrees, retaining the directed axis used by the reconstruction. The LOW/HIGH arrays in campaign.py bound each arm. Bead 2 remains below 3. A conservative circular envelope around each nominal stroke includes half its amplitude, epsilon and bead radius. Reject proposals whose envelopes overlap. This is a design constraint on nominal strokes, not a measurement of the instantaneous gap.

The design point uses the archived square input of amplitude 3, period 0.184715, control/input ratio 0.5, control bias -60 degrees and the archived integration step 0.00000625. Search uses the archived zero temperature, two fixed initial-condition seeds and a step at simulation time 40. For each seed and gate simulate an unshifted reference, a +45 degree input step, and a -45 degree step with identical seed. Across the common event-phase time grid, subtract the unshifted output phase from the perturbed output phase and remove the pre-step circular offset. Use the last 8 of 16 carrier cycles following the step. The pre-step reference uses the last 8 cycles before the step. Gate OFF uses zero control force.

For each sign s, the ON error is the sample average of 1 - cos(delta - s), equally weighting repeats. Use radians. Divide the worse signed error by 1 - cos(45 degrees), so a zero shift for both signs costs one. For OFF, compute the complex averages z(n,s) of exp(i n delta) for n from 1 to 4, equally weighting repeats. OFF leakage is the mean over n of |z(n,+) - z(n,-)| squared, divided by four. This bounded proxy measures separation in four circular moments. It can miss other forms of information leakage. The loss is the sum of these terms. Report minus, plus and off_leak separately. A repeat lacking output crossings in its scoring windows receives loss 8. Engine or input errors stop the run and preserve the preceding checkpoint. Accept lower losses and accept uphill proposals with probability exp(-delta_loss/0.07). The temperature is a starting choice. Inspect acceptance by move type and between-chain diversity before increasing the pilot budget.

## Ranking and independent tests

Select re-evaluates each chain best and start_T on the same ten fresh seeds. Results are cached per configuration and seed. Candidates are ranked by aggregate validation loss. Keep at most three whose RMS distance from every previous selection (including start_T) is at least 0.5, scaling x/y by 2 length units and directed angle by 20 degrees. The baseline is always included. Examine validation.csv for whether any selected device actually improved on the baseline. A best visited point is a sampled candidate, not evidence for a global minimum. Use --finalists, --distinct, --validation and --repeats on select for alternative budgets; the full report adapter supports one to ten repeats.

Reports run the original full stationary, paired-step and switching protocols with fresh characterisation seeds. The independent message simulations use balanced 32-bit words across ten repeats by default, the demonstration word 10110010 and repeated gate switching. All geometries use half-symbol lengths of 4, 8 and 16 carrier cycles for a matched rate comparison. Readout is the signed phase shift between the reference and pulse portions of each bit. Invalid decodes count as failures. The annotated traces show repeat zero. message_map.csv also reports standard errors across repeated words. An OFF balanced error near one half describes this decoder at this rate.

## Outputs

- baseline.json and chain_*.sqlite hold the baseline score and committed chains. search_history.csv and search_progress.png are produced by select.
- validation.csv includes the training finalists' held-out component scores, the starting T and selection flags. selection.json points at the geometry-specific report directory.
- report_*/characterisation/NAME contains geometry.png, full/*.png, phase_circles/*.png, numerical tables and reusable phase cache.
- report_*/messages/NAME contains timing.png, demo.png, switch.png, message_performance.png, message_map.png, per-bit records, summary tables and trajectories.
- pack produces report_*_review.tar.gz with plots, numerical summaries, received bits and initial/final configurations. Raw trajectories and chain databases remain on the server.

Changes to search or model code should use a new SIX_OUT directory. Search and select check the saved code and engine hashes. Run select again after extending search to refresh the comparison. Stage commands do not submit or reserve cluster resources.

If the old run directories are unavailable, bash six_bead_campaign/run.sh benchmark --replay-reference --workers 12 regenerates the short-window benchmark from the bundled seven-bead configuration and its ten archived initial-condition seeds. This takes 90 solver runs. The ordinary benchmark reads existing trajectories. After pilot or search, proposal_summary.csv reports acceptance and geometric validity by move type.

The bundled seven_bead_short_window.csv contains the ten-seed replay using the event-enabled engine. At control/input 0.25, the bead-5 negative and positive angular losses were 0.31469 and 0.03555. At 0.5 they were 0.04692 and 0.07561. Combined scores were 1.08271 and 0.26644 respectively, with the same ordering on each five-seed half. The OFF contribution of 0.00829 is common to both comparisons and measures the four-moment proxy only. On the server, benchmark against your stored trajectories for a direct comparison.

device_comparison.png compares the selected devices with the starting T using fresh validation seeds and independent message words. The left-hand error bars are leave-one-repeat-out jackknife standard errors of the composite loss. They do not include the effect of selecting finalists. Right-hand error bars are standard errors across words.
