# Frozen records

Scripts and raw numbers behind the pilot, the floors of the brief and the choice of benchmarks, from the
sessions of 26 and 27 December 2026. Reference only: the package never imports from here, and the paths
inside are those of the original session. The new code recomputes the pilot (`stage.py 1 --only unit_test`)
and the floors (`scripts/floors.py`).

| Folder | What it holds |
|---|---|
| `pilot/` | Pilot problem. `common.py`, `train.py`, `score.py`: first runs and the follow-up with the second-order step. `train_sig.py`, `train_fast.py`, `train_level2.py`: runs with signature words. `protocol.md`: rules fixed before the runs. `runs.json`: settings, loss curves and final errors of every run. `scores_main.json`, `scores_follow.json`: errors on 200,000 fresh paths. `two_level.json`, `ideal_average.json`: Feynman-Kac estimates. |
| `floors/` | `brief_floors.py`: nested simulation (C inside Python). `floor_table.json`: the table of the brief, % of the spread at 2, 4 and 8 steps. `limits_*.json`: the same with standard errors. |
| `candidates/` | Screens of other systems, with equations and parameters. `left_over.json`, `screen.json`: spread left with 3 coefficients, 4 coefficients, 3 + area. `fibre.json`: splitting schemes with and without the area. |
| `cost/` | Time to draw the inputs, and how many solver steps match the best map. |

Names in the pilot files: L3 = A0, L4 = A0+, L2A = two coefficients with the area, L3A = B, LOG3 = E,
SIG2 = F2, SIG3 = F3, W3A = B in raw words, TRI = B with two of the level-3 coordinates; `em` = Euler
target, `so` = second-order step.
