# Final evaluation protocol (written 2026-12-01, before any held-out outcome was seen)

Fixes what the final results measure and how, before the data existed, so the story follows the data and not the
other way round. Runs: `python -m carla_rl.scenarios.run_circuit` (one run per plan, driver and car).
Analysis: `python -m carla_rl.analysis.final_results`, which writes the per-encounter table
`artifacts/runs/circuit/w12_heldout/final_encounters.csv`; charts: `python -m carla_rl.figures.final_figures`.

## Why a new, held-out test set
The 15 development plans (Town10HD seeds 0-5, Town05 0-3, Town02 0-4; 92 encounters) were used to choose the training
variant and the final model, so scores on them are optimistic. The final numbers come from **new plans never used for any
choice**: Town10HD seeds 6-11, Town05 4-7, Town02 5-9 (same per-town counts). Development-set numbers stay as backup only.
Evaluation is deterministic (Week 10: 3 repeats identical on all 92), so the variation that matters is between training
seeds, not between repeat runs.

## Drivers (all frozen; none tuned on these plans or on these cars)
- **Learned policy, 7 seeds**: side-balanced recipe (CARLA's car). s1-s3 = the existing final model;
  s4-s7 trained 2026-12-01 with the identical recipe (manifest diff: only seed, steps, and new off-by-default options).
- **Baseline rule**: full brake + swerve toward the side with more room (`--scripted-aim wider_side`).
- **Brake only**: full brake, no swerve (`--fixed-u 0`), same car limits as everyone (primary baseline).
- **Brake only, 100% brakes** (realistic car only): the strongest braking CARLA allows, as a generous check.

## Cars (only the car settings change; same plans, speed 35 mph, per-tick control, 2 laps x 4 hazards)
- **Realistic car (headline)**: full lock 35 deg, tire friction 1.2 (~1 g), steering 4.0/s (~140 deg/s), brake cap 75%.
- **CARLA default car (reference)**: 70 deg lock, ~2.3 g grip, no rate limit, full brakes.

## Outcome and metrics (per encounter)
- **Safe** = `ego_safe_success` (no contact the car caused, stayed on drivable road), as in every earlier week.
- Clearance (`min_clearance_m`), contact speed, sideways offset (`max_abs_route_lateral_m`).
- **Comfort** (from the saved traces via `encounter_metrics`, normal-speed ticks only): peak sideways acceleration (g),
  peak jerk, peak braking; plus tire stress (`tire_stress_peak_mps2`, `tire_stress_integral_mps`).

## Questions, comparison, number, chart
- **RQ1. Does steering beat braking alone?** Realistic car: brake only vs baseline rule vs learned (7 seeds).
  Number: % of held-out encounters safe (learned: mean of 7 seeds and min-max range). Paired by encounter for each seed:
  "saves X that brake only misses, misses Y it saves", exact McNemar test. Chart: horizontal bars, one dot per seed.
- **RQ2. Does the car change the answer?** Each driver's % safe on the CARLA default car vs the realistic car.
  Number: change in points per driver. Chart: slope chart (cars by position, drivers by color).
- **RQ3. When does steering pay off?** Realistic car. % safe by warning time (`ttc_s`) in 3 bins with equal encounter
  counts (tertiles of the held-out encounters' warning times, fixed from `ttc_s` alone, not from outcomes), per driver.
  Chart: one line per driver.
- **Comfort.** Realistic car, encounters that every driver handles safely (so crashes don't skew it):
  median peak sideways g, peak jerk, tire stress per driver. Reported as numbers next to RQ1/RQ3, chart optional.

## Validity rules (decided now)
- Every run should reach all of its planned hazards. A run that stops early ("stuck") is rerun once; if it still stops,
  its missing encounters are reported, and paired tests use only encounters every driver reached.
- Determinism spot check: 1 plan per town, one learned seed, realistic car, rerun -> outcomes must match.
- Brake-only stopping distance should match the calibration (realistic car ~35 m from 15 m/s).
- Report whatever comes out, including a tie or a loss for the learned policy. Caveats stated once: CARLA's braking is
  weak (~0.33 g realistic car, ~0.48 g default car vs ~0.8 g real); ~1 stuck recovery per run on the realistic car
  (between encounters); retraining on the realistic car did not help (Week 11, 5 seeds).
