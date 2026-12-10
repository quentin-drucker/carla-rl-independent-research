# Research artifacts

Trained models, result tables and figures. Code lives in `src/carla_rl/`. Raw per-run data
(per-tick traces, training checkpoints, videos) is large and regenerable, so it stays out of git
(see `.gitignore`). What is tracked here are the models, summaries and figures needed to inspect
the results.

## Layout

| Path | Contents | Produced by |
|---|---|---|
| `final_models/steering_policy_seed1..7/` | The seven final SAC steering policies, each with its training `manifest.json` and `episodes.csv` (see `final_models/README.md` for source commits) | `rl/train_steering.py` |
| `runs/circuit/w12_heldout/final_encounters.csv` | One row per held-out encounter and driver: the data behind the final results | `analysis/final_results.py` |
| `runs/circuit/w13_longer_warning/final_encounters.csv` | The same encounters with 2.25–3.2 s of warning (supplementary check: brake only, rule, seeds 1–3) | `analysis/final_results.py --run-dir` |
| `figures/paper/` | Final results charts, white background (paper) | `figures/paper_figures.py` |
| `figures/deck/` | The same charts in presentation style; `deck_*` from development data, `final_*` from held-out data | `figures/deck_figures.py`, `figures/final_figures.py` |
| `figures/fig_*.png`, `figures/*.csv` | Development-set circuit figures and the tables they plot | `figures/circuit_figures.py`, `analysis/swerve_strategy.py`, `analysis/walking_speed.py` |
| `checkpoints/` | Spring-2026 braking-only SAC models (`sac_v3_1600k` was the final one) | `rl/train_braking.py` |
| `runs/2026MMDD_HHMMSS/` | Spring-2026 fixed-profile sweeps: `sweep_summary.csv` plus figures; `20260417_202355` is the final 4-profile x 200-scenario grid | `scenarios/sweep.py`, `analysis/braking_profiles.py` |
| `runs/analysis/` | SAC evaluation tables, brake calibration, and plots (mostly spring 2026) | `rl/eval_braking.py`, `evaluation/brake_calibration.py`, `figures/*` |

Paths in the "Produced by" column are relative to `src/carla_rl/`.

## Reading order

When checking a result, start with the summary tables (`final_encounters.csv`, `sweep_summary.csv`,
the `*.csv` next to each figure) and the model manifests. Raw traces are needed only for tick-level
questions, and they are not in this repository.
