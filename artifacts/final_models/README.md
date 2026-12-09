# Final steering policies

Seven SAC steering policies trained with the same recipe and different seeds. They produced the
held-out results in the main README. Each folder holds:

- `final_model.zip`: the Stable-Baselines3 SAC model (load with `SAC.load`, or pass the path to
  `python -m carla_rl.scenarios.run_circuit --model ...`)
- `manifest.json`: training arguments, reward weights, SAC settings, and the source commit
- `episodes.csv`: one row per training episode

## Source commits

The repository history was rewritten once to remove private working notes, which changed every
commit ID. The `git_commit` recorded in each `manifest.json` is the ID from before that rewrite. The
same code is at these commits in the current history:

| Seeds | `git_commit` in manifest | Commit in this repository |
|---|---|---|
| 1, 2, 3 | `ab83737e790c` | `31d2b0f` feat: train some episodes in the left lane so the room is on the right |
| 4 | `c61b6909aca0` | `27e5957` feat: deck_figures.py, presentation-styled results charts for the final deck |
| 5, 6, 7 | `4e410449178c` | `e452aa0` feat: final_results.py, held-out results table and the planned comparisons |

The code changed between these commits. The manifests show that seeds 4–7 used the same training
settings as seeds 1–3 apart from the seed. Their manifests also record two options added later
(`raw_inputs`, `blank_inputs`), both at their "off" values.
