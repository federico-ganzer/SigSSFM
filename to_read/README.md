# Papers

PDFs are named `<arXiv id>_<first author>_<topic>.pdf` and are not tracked by git. Papers behind the test
problems are in [benchmarks/](benchmarks/README.md).

## Start here

| Paper | Why |
|---|---|
| [Brief](PathSignatureSSFMs.pdf) | Hypotheses, arms, benchmarks and protocol of this project. |
| [Preprint template](preprint.tex) | Structure of the arXiv paper, with method text, figures and tables. Grey notes say what goes where, red brackets mark gaps. Build: `latexmk -pdf -cd to_read/preprint.tex`. |
| [McCallum et al. 2026, Strong stochastic flow maps](2606.01086v2.pdf) | The base method. Joining rule: Prop. B.5. Few-step error limited by the noise approximation: App. E.1. Only additive noise is tested. Its third group of experiments is outside our scope. |
| [Foster and Habermann 2023, Lévy area expansions](2102.10095v2_Foster-Habermann_Levy-area-expansions.pdf) | Thm 5.4: best estimate of the area from Legendre coefficients, and its error. The floor in the brief rests on it. |
| [Chevyrev et al. 2026, Orthogonal polynomials on path-space](2602.18808v1.pdf) | Legendre coefficients are signature words after Gram-Schmidt. |

## Flow maps

| Paper | Why |
|---|---|
| [Blasingame et al. 2026, Improved training of SSFMs](2610.29605v1_Blasingame_improved-SSFM-training.pdf) | Derivative-based loss on an ODE driven by the Legendre noise. Its area is the best estimate only, so the floor stays. Later hypothesis H6. |
| [Pan et al. 2026, Itô maps](2606.11156v2_Pan_Ito-maps.pdf) | The other strong map. Karhunen-Loève inputs, additive noise. |
| [Boffi et al. 2025, Flow maps by self-distillation](2505.18825v2_Boffi_flow-maps-by-self-distillation.pdf) | Where the training objective comes from (ODE case). |
| [Holderrieth et al. 2026, Diamond maps](2602.05993v3_Holderrieth_diamond-maps.pdf) | Weak map: the law only, not tied to a noise path. Repacked for size: 14 pictures are stored as high-quality JPEG. |
| [Kiyohara et al. 2025, Neural stochastic flows](2510.25769v1_Kiyohara_neural-stochastic-flows.pdf) | Weak map that does allow state-dependent noise. |

## Signatures

| Paper | Why |
|---|---|
| [Chevyrev and Kormilitzin 2016, Primer](1603.03788v2.pdf) | Definitions, Chen's rule, log-signature. |
| [Lyons and McLeod 2024, Signature methods in machine learning](2206.14674v7.pdf) | Survey. |
| [Morrill et al. 2020, Generalised signature method](2006.00873v2_Morrill_generalised-signature-method.pdf) | Raw signature against log-signature on time series. Background of the basis ablation. |

## Lévy area and strong solvers

| Paper | Why |
|---|---|
| [Foster et al. 2020, Polynomial approximation of Brownian motion](1904.06998v3_Foster_polynomial-approximation-of-BM.pdf) | The Legendre expansion of a noise path. |
| [Foster 2024, Approximating the signature of Brownian motion](2409.10118v2_Foster_approximating-the-signature-of-BM.pdf) | Cheaper approximations of some level-3 words. Useful if arm E is to run without a fine path. |
| [Jelinčič et al. 2025, Generative modelling of Lévy area](2308.02452v2_Jelincic_generative-Levy-area.pdf) | A learned sampler of the area, for more than two channels. |
| [Giles and Szpruch 2014, Antithetic multilevel Monte Carlo](1202.6283v4_Giles-Szpruch_antithetic-MLMC.pdf) | Averages without the area. Opponent in H4. |

## Learned path-wise solvers (prior work)

| Paper | Why |
|---|---|
| [Liu et al. 2022, Seven-league scheme](2009.03202v5_Liu_seven-league-scheme.pdf) | Learned large steps for scalar SDEs, where no area exists. |
| [Rouhvarzi 2026, Learned flows on manifolds](2612.39319v1_Rouhvarzi_learned-flows-on-manifolds.pdf) | State-dependent noise. No experiments; steps take only the noise increments. |
| [Shi et al. 2026, Expanding the chaos](2601.01021v2_Shi_expanding-the-chaos.pdf) | Wick-Hermite features of finitely many linear ones: same floor as linear inputs. |
| [Eigel and Miranda 2024, SDEONet](2402.03028v2_Eigel-Miranda_functional-SDE-approximation.pdf) | Polynomial-chaos features, fitted to simulated solutions. |
| [Hu et al. 2022, Neural operator with regularity structure](2204.06255v4_Hu_neural-operator-regularity-structure.pdf) | Nonlinear noise features for SPDEs, fitted to simulated solutions. |
| [Compagnoni et al. 2023, Randomized signatures](2201.00384v3_Compagnoni_randomized-signatures.pdf) | Random projections of the signature as a reservoir. |
| [Ge et al. 2025, Sig-DEG](2508.16939v2_Ge_Sig-DEG.pdf) | Signature inputs in distilled diffusion samplers, but only words with one noise letter. |
| [Morrill et al. 2021, Neural rough differential equations](2009.08295v4_Morrill_neural-RDEs.pdf) | Log-signature inputs to a learned vector field (log-ODE method). |

## Uses

| Paper | Why |
|---|---|
| [Williams et al. 2018, Information-theoretic MPC](1707.02342v1_Williams_MPPI.pdf) | Path-integral control weights sampled noise paths by cost. |
| [Tepakbong et al. 2026, PINNs with Feynman-Kac labels](2606.00643v2.pdf) | Link to the FK-PINN project. Mean exit time problem. |

## References of the brief that are not here

The sources of the vehicle (Long et al. 2012) and of the magnet (García-Palacios and Lázaro 1998) are in the
[benchmarks index](benchmarks/README.md).

Open copies, one click each (they could not be downloaded automatically):

- Giles 2008, Multilevel Monte Carlo path simulation: [Oxford archive](https://ora.ox.ac.uk/objects/uuid:d9d28973-94aa-4179-962a-28bcfa8d8f00/datastreams/ATTACHMENT01), doi 10.1287/opre.1070.0496
- Lyons 1998, Differential equations driven by rough signals: [EMS Press](https://ems.press/journals/rmi/articles/5137)
- Castell and Gaines 1996, ODE approach to strong schemes: [Numdam](https://numdam.org/item/AIHPB_1996__32_2_231_0/)

No open copy found (library access):

- Clark and Cameron 1980, Maximum rate of convergence: [doi](https://doi.org/10.1007/bfb0004007)
- Dickinson 2007, Optimal approximation of the second iterated integral: [doi](https://doi.org/10.1080/07362990701540592)
- Savage 1998, Strapdown integration part 1: [doi](https://doi.org/10.2514/2.4228)
- Chen 1957, Integration of paths, Annals of Mathematics 65(1), 163-178
- Kloeden and Platen 1992, Numerical Solution of Stochastic Differential Equations (book)
