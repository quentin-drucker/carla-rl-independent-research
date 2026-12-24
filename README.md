# Learning to Brake and Swerve for Pedestrians in CARLA

Safety-focused reinforcement learning for autonomous driving in the
[CARLA](https://carla.org/) 0.9.16 simulator. Independent research by Quentin Drucker at
Connecticut College (2026).

**Paper:** [*Safety-Focused Reinforcement Learning for Autonomous Driving via Parameterized
Rare-Hazard Scenarios in CARLA*](docs/paper.pdf) (PDF, December 2026). It covers the method,
every result below, and the limitations in full.

When a pedestrian steps into the car's path, a **Soft Actor-Critic (SAC)** policy decides how hard
to brake and where across the road to steer. Classical code handles everything else: route
following, cruise speed, and returning to the lane afterwards. The policy is trained on single
encounters, then evaluated on **city circuits**: the car drives laps of a town while pedestrians
appear at random points ahead of it.

![Share of 87 held-out encounters handled safely on the realistic car](artifacts/figures/paper/final_safety.png)

## Main results

Final evaluation on **87 held-out encounters** (hazard plans in Town10HD, Town05 and Town02 that were
never used for any design choice), with the protocol fixed before any outcome was seen
([docs/final_evaluation_protocol.md](docs/final_evaluation_protocol.md)). *Safe* means no contact
caused by the car and the car stayed on drivable road.

| Driver | Realistic car | CARLA's default car |
|---|---|---|
| Brake only | 6.9% | 40.2% |
| Brake only, 100% brakes | 14.9% | n/a |
| Baseline rule: full brake + swerve to the side with more room | 37.9% | 77.0% |
| **Learned policy** (mean of 7 seeds, range) | **31.2%** (24.1–40.2%) | **55.3%** (43.7–67.8%) |

- **Steering clearly beats braking alone.** Every learned seed saves far more encounters than brake
  only (exact McNemar test, p ≤ 3e-4 for each seed).
- **The learned policy does not beat the simple rule.** Six of seven seeds are statistically
  indistinguishable from it; one seed is worse (p = 0.012), but not after a Holm correction for
  testing seven seeds.
- **A held-out test changed the conclusion.** On the 92 development encounters used to choose the
  training recipe and the final model, the three original seeds appeared to beat the rule on the
  realistic car (47% vs 40%). On the held-out encounters the same seeds scored 36% against 38%.
- **The learned policy drives more smoothly.** On encounters handled safely by both, the learned seeds
  have lower peak jerk than the rule (medians of 66–86 vs 102–104 m/s³ across seeds) and brake more gently.
- **The car model changes the answer.** CARLA's default car grips at about 2.3 g; the realistic car
  (35° steering lock, about 1 g of grip, steering-rate limit, 75% brake cap) cuts every driver's
  success rate sharply.
- **The held-out test is deliberately near the physical limit.** Pedestrians appear 0.6–1.5 s
  (about 9–24 m) ahead, well inside the realistic car's roughly 35 m stopping distance. A
  supplementary check, added after these results, reran the same 87 encounters with 2.25–3.2 s of
  warning (about 35–50 m): brake only 98.9%, learned policy 98.5% (seeds 1–3), baseline rule 90.8%,
  and no driver touched a pedestrian. The rule's extra failures were swerves off the road where
  braking alone was enough ([protocol addendum](docs/final_evaluation_protocol.md#addendum-2026-12-09-longer-warning-check)).
- Evaluation is deterministic: repeated runs give identical outcomes.

Caveats: hazard onset is scripted at a set time to collision (an oracle, not perception), CARLA's
braking is weaker than a real car's, and pedestrians are trained at one walking speed.

## How the system works

```
 route following + cruise (classical)  ──►  pedestrian hazard starts  ──►  SAC policy, 50 Hz
                                                                            outputs: brake [0, 1]
                                                                                     aim u [-1, 1]
                                                                            (left ↔ right of the road)
                                    merge back to the lane (classical)  ◄──  hazard over
```

- **Observation (14 inputs):** speed, LiDAR proximity, time to collision, previous brake, hazard flag,
  stopping feasibility, the left/right edges of the drivable "passage", the pedestrian's predicted
  lateral position and sideways speed, distance to the pedestrian's line, the car's lateral offset and
  heading error, and the previous aim.
- **Training:** one hazard per episode at rotating locations in Town05 and Town01, pedestrians crossing
  from either edge or standing still, warning times of 0.5–1.6 s, half the episodes in the left lane,
  150k steps per seed ([`rl/train_steering.py`](src/carla_rl/rl/train_steering.py)).
- **Evaluation:** [`scenarios/run_circuit.py`](src/carla_rl/scenarios/run_circuit.py) drives the
  circuits and scores each encounter with the controller-independent protocol in
  [`evaluation/encounter_metrics.py`](src/carla_rl/evaluation/encounter_metrics.py).

### Project history

1. **Spring 2026, braking only.** A repeatable pedestrian-intrusion scenario on Town04, four fixed
   automatic-emergency-braking (AEB) profiles, and an SAC policy that controls only the brake. A later
   re-audit under a common protocol found that SAC made contact in 36.5% of 200 matched scenarios,
   against 30–38% for the fixed profiles: no advantage.
2. **Fall 2026, braking and steering.** Vehicle physical-limit studies, scripted swerve-and-merge-back
   controllers, and a deterministic steer-plus-brake baseline. Scripted steering into the passage
   avoids a standing pedestrian with as little as 0.5 s of warning; braking alone needs 1.2–1.4 s.
   This led to a learned brake-and-steer policy and the city-circuit evaluation above.

## Repository layout

```
src/carla_rl/          the Python package
  sim/                 CARLA plumbing: connection, spawning, camera, physics backend, map queries
  perception/          LiDAR sensor and LiDAR-based hazard detection
  geometry/            pure geometry (no CARLA): clearances, contact checks, passage, avoidability
  control/             classical driving: lane following, swerve, merge-back, braking authority
  scenarios/           scenario config, pedestrian intrusion, sweeps, the city circuit
  rl/                  Gymnasium environment, reward, SAC training and evaluation
  evaluation/          encounter metrics, per-tick trace records, vehicle physics harness
  analysis/            offline result analysis (no CARLA needed)
  figures/             figure scripts for results, the presentation, and the paper
  experiments/         numbered CARLA experiments exp04–exp27 (see below)
  tools/               small utilities
  paths.py             repository and CARLA install locations
tests/                 offline unit tests (no CARLA needed)
artifacts/             trained models, result tables, figures (see artifacts/README.md)
docs/                  the paper (paper.pdf), evaluation protocol and how-to guides
legacy/                the earliest spring-2026 prototype scripts, kept for reference
```

## Setup

Requires Windows, Python 3.12, and CARLA 0.9.16.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .                        # makes `python -m carla_rl...` work from anywhere
$env:CARLA_ROOT = "C:\path\to\CARLA_0.9.16"
```

## Running things

Everything runs as a module from the repository root.

**Offline (no simulator):**

```powershell
python -m unittest discover -s tests              # 548 unit tests, a few seconds
python -m carla_rl.analysis.final_results         # the held-out numbers above (needs the local run logs)
python -m carla_rl.figures.final_figures          # final results charts, from the tracked results table
python -m carla_rl.figures.paper_figures          # white-background versions for print
```

**With CARLA running** (`& "$env:CARLA_ROOT\CarlaUE4.exe" -RenderOffScreen`, or without the flag to watch):

```powershell
# Drive a city circuit with a final policy (add --watch to follow the car)
python -u -X utf8 -m carla_rl.scenarios.run_circuit --map Town05_Opt `
    --model artifacts/final_models/steering_policy_seed1/final_model.zip --steer-commit per_tick --u-min -1

# The baseline rule, no model
python -u -X utf8 -m carla_rl.scenarios.run_circuit --scripted-aim wider_side --steer-commit per_tick

# Train a steering policy (the final recipe; settings recorded in each model's manifest.json)
python -u -X utf8 -m carla_rl.rl.train_steering --commit per_tick --steps 150000 `
    --walker right_edge left_edge stationary --ttc-range 0.5 1.6 --lock-delay-s 0.5 --merge-back `
    --u-min -1 --left-lane-share 0.5 --circuit-map Town05_Opt Town01_Opt --seed 1
```

Add `--steer-rate-limit 4.0 --max-brake 0.75 --max-steer-angle 35 --tire-friction 1.2` to
`run_circuit` for the realistic car. Every script documents its own options in its module docstring
and `--help`. Run outputs go to `artifacts/runs/` (not tracked in git).

## Trained models

- [`artifacts/final_models/`](artifacts/final_models): the seven final steering policies (seeds 1–7)
  behind the results above. Each folder holds the model, its training `manifest.json` (git commit,
  arguments, reward weights) and per-episode training log `episodes.csv`.
- [`artifacts/checkpoints/`](artifacts/checkpoints): the spring-2026 braking-only SAC models.

## Experiments

The numbered experiments in [`src/carla_rl/experiments/`](src/carla_rl/experiments) are the evidence
behind individual design decisions. Each one documents its question, setup and result in its
docstring. They were named `testNN` while the research was under way, and comments still use that
name.

| # | Question |
|---|---|
| exp04 | Can the car follow a route, shift sideways, hold the offset and return? |
| exp06–08 | Scripted swerves around a pedestrian: left/right, timing, and how offset size changes clearance |
| exp09–12, exp15 | Vehicle physical limits: braking, steering lock, rollover, throttle/brake symmetry |
| exp13, exp21–22 | Is the lane we would swerve into occupied by another vehicle? |
| exp14 | Trajectory recording and visualization of repeated runs |
| exp16–20, exp23 | Swerve-and-merge-back safety, and braking on the car's own swept path |
| exp24–25 | Is CARLA's built-in Chrono physics usable? (No: a braked car does not hold still) |
| exp26 | Deterministic steer-plus-brake baseline: how much does steering help? |
| exp27 | Re-scoring the spring braking profiles under the common encounter protocol |

## License

The code, trained models and data in this repository are © 2026 Quentin Drucker, released under
[Creative Commons Attribution-NonCommercial 4.0](LICENSE) (CC BY-NC 4.0). In short:

- You may download, use, change and share them for free, for noncommercial purposes.
- You must credit Quentin Drucker, link to this repository and the license, and say if you changed
  anything. For academic work, cite [CITATION.cff](CITATION.cff).
- Commercial use needs my written permission first.

The paper ([docs/paper.pdf](docs/paper.pdf)) is © 2026 Quentin Drucker, all rights reserved.
