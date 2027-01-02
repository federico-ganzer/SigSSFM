# SigSSFM

**Path-signature inputs for strong stochastic flow maps**

Federico Ganzer · IIB project, Department of Engineering, University of Cambridge

A strong stochastic flow map (SSFM) jumps from the state at one time to the state at a later time, along a given noise path ([McCallum et al. 2026, Strong stochastic flow maps](2606.01086v2.pdf)). The goal of this project is to strengthen the learned flow map by using path-signature inputs ([Chevyrev et al. 2026, Orthogonal polynomials on path-space](2602.18808v1.pdf)) to reduce the error of the map, particularly in the presence of state-dependent noise, which is experienced in a multitude of applications. The project is structured in two stages, with the first stage being a pilot problem that tests the feasibility of the approach, and the second stage being a more comprehensive set of experiments that explore the performance of the method across a range of scenarios. For a full theoretical background, see the brief.


## Structure

| Folder | Content |
|---|---|
| `src/sigssfm/` | the package; `inputs.py` defines the arms, `flowmap.py` the map, `train.py` the loss |
| `configs/` | protocol, benchmarks, run plan (`stages.yaml`) |
| `scripts/` | stages, single runs, tables, plots, checks on trained maps, floors, timing |
| `figures/preprint/` | figures of the preprint as PGF files, drawn by `scripts/preprint_figures.py`, and their data |
| `tests/` | checks of the maths and of the training loop |
| `experiments_proposals/` | source of the brief |
| `to_read/` | papers, with an index; template of the preprint (`preprint.tex`); test problems in `to_read/benchmarks/` |
| `experiment_logs/` | one note per experiment; the pilot is the first |
| `session_logs/` | one file per day of work |
| `legacy/` | frozen scripts and raw numbers behind the pilot and the brief |
