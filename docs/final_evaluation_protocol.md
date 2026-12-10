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

## Addendum (2026-12-09): longer-warning check
Added after the held-out results had been reviewed, so it is not part of the plan above and its tests are exploratory.
Question: are the low held-out percentages a property of the drivers, or of the deliberately late warnings (pedestrians
9-24 m ahead, inside the realistic car's ~35 m stopping distance)?
- **Same encounters, more warning.** The same 15 held-out plans, realistic car, 35 mph, with `--ttc-range 2.25 3.2`
  added to `run_circuit` (default 0.6-1.5 s), which puts the pedestrian about 35-50 m ahead at cruise speed. A plan seed
  keeps its spots and walkers; only the warning time changes. These warnings lie outside the trained 0.5-1.6 s.
- **Drivers:** brake only, brake only with 100% brakes, baseline rule, and learned seeds 1-3 (the original final model,
  chosen before running, not by score). One run per plan and driver, e.g.
  `python -u -X utf8 -m carla_rl.scenarios.run_circuit --map Town05_Opt --laps 2 --hazards-per-lap 4 --seed 4
  --steer-commit per_tick --ttc-range 2.25 3.2 --steer-rate-limit 4.0 --max-brake 0.75 --max-steer-angle 35
  --tire-friction 1.2 --model artifacts/final_models/steering_policy_seed1/final_model.zip`
  (logs named as in the main test, in `artifacts/runs/circuit/w13_longer_warning/`).
- **Analysis:** `python -m carla_rl.analysis.final_results --run-dir artifacts/runs/circuit/w13_longer_warning` writes
  `final_encounters.csv` there (tracked); chart: `final_longer_warning.png` from `figures/final_figures.py`. The same
  blocked-pedestrian encounter is excluded, leaving 87.
- **Result:** brake only 98.9% (both variants), learned 98.5% (97.7-98.9%), rule 90.8%. No driver touched a pedestrian;
  every failure was leaving the road. One Town02 encounter was failed by every driver (stopped, a wheel ~0.5 m over the
  edge). The rule's seven further failures were ~4 m swerves off the road in Town10HD where braking alone sufficed:
  seeds 1 and 2 were safer than the rule in 7 encounters and less safe in none (exact McNemar p = 0.016); seed 3 was
  safer in 7 and less safe in 1 (p = 0.07); no seed differed from brake only.
