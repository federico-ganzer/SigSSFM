# Papers behind the test problems

Numbers are the smallest path error the inputs allow at four steps, in % of the spread, from nested
simulation: 3 Legendre coefficients per channel (SSFM) / 4 coefficients / 3 with the area. A large gap
between the first and the last means the area can help. The table of all screened systems, with the
settings, is in `.claude/context.md`.

## In the run plan

| System | Papers | What we take |
|---|---|---|
| Vehicle, 8.8 / 7.4 / 1.8 | Long et al. 2012, The banana distribution is Gaussian: [open copy](https://roboticsproceedings.org/rss08/p34.html) | Wheel noise acts along the heading and the turn rate. We add steering back to an axis and the switch c. |
| Magnet, 11.0 / 9.3 / 2.7 | García-Palacios and Lázaro 1998, Phys. Rev. B 58, 14937: [doi](https://doi.org/10.1103/PhysRevB.58.14937), no open copy found. [García-Palacios 2000, review](0906.5246v1_Garcia-Palacios_magnetic-nanoparticles-review.pdf) covers the same model | Stochastic Landau-Lifshitz-Gilbert equation with thermal field, uniaxial barrier. |
| Magnet, theory | [Panda 2026, stochastic Landau-Lifshitz-Baryakhtar equation](2612.20483v1_Panda_stochastic-LLBar-with-areas.pdf) | Non-commuting noise and area corrections for a magnetic field equation. Only abstract and introduction read. |
| Pilot | [SSFM paper](../2606.01086v2.pdf) | Its toy drift X - X^3, in two coordinates, plus a Feynman-Kac weight. |

## Candidates with state-dependent noise (not in the plan)

| System | Papers | What they give |
|---|---|---|
| Optical fibre with random birefringence (Manakov equation), 33.0 / 28.6 / 20.7 and 8.5 / 7.1 / 2.3 | [Berg et al. 2020, Lie-Trotter splitting](2010.15679v1_Berg_Lie-Trotter-Manakov.pdf), [Berg et al. 2020, exponential integrators](2005.04978v1_Berg_exponential-integrators-Manakov.pdf), [Gazeau 2013](1308.1576v2_Gazeau_Manakov-strong-order.pdf) | Published test problems and schemes. All have strong order 1/2, because none uses the area. |
| Same, physical sizes | [Pilori et al. 2019](1906.08182v3_Pilori_PMD-and-nonlinear-interference.pdf), [Banner et al. 2026, BIFROST](2510.01212v2_Banner_BIFROST-PMD-model.pdf) | Dispersion values of real fibres. |
| Qubit with two readouts at once, 19.6 / 16.9 / 5.6 | [Hacohen-Gourgy et al. 2016](1608.06652v3_Hacohen-Gourgy_two-axis-qubit-readout.pdf) | The experiment: two non-commuting quantities, 16 ns bins. |
| Same, coarse records | [Guilmin et al. 2025](2505.20382v1_Guilmin_time-averaged-measurement.pdf), [Hutin and Tilloy 2026](2607.18392v2_Hutin_Calculus-of-Robinet.pdf), [Koolstra et al. 2021](2108.12023v2_Koolstra_qubit-trajectories-neural-network.pdf) | Best state estimate from bin averages only, which is our floor question. Koolstra: one readout axis, recurrent network. |
| Attitude from a noisy gyroscope, 13.0 / 11.0 / 3.3 | [Forster et al. 2016](1512.02363v3_Forster_IMU-preintegration.pdf), [Tang et al. 2021](2109.03010v2_Tang_IMU-preintegration-accuracy.pdf) | Preintegration of a recorded signal between frames. |
| Same, as an SDE on a group | [Kieffer and Wall 2025](2502.19714v2_Kieffer_Lie-groups-attitude-estimation.pdf), [You and Luo 2026](2611.22518v1_You_feedback-particle-filter-multiplicative-noise.pdf) | Attitude and pose with state-dependent noise. |
| Mixing by random currents, 19.3 / 17.3 / 6.9 (six flow modes) | [Crisan and Lang 2026](2610.35352v1_Crisan-Lang_stochastic-transport-models.pdf) | Stochastic transport with modes calibrated from data: 51 / 107 / 225 modes for 50 / 70 / 90% of the variance on a 64 x 64 grid. |
| Quadrotor velocity, 1.0 / 0.84 / 0.13 | [Minařík et al. 2024](2407.09812v1_Minarik_MPPI-for-drones.pdf), [Nazarians et al. 2026](2611.40124v1_Nazarians_LiquidMPPI.pdf) | Path-integral control in flight: noise levels, 896 rollouts of 15 steps. Learned drone dynamics. |
| Coulomb collisions, 2.4 / 2.1 / 0.20 | [Rosin et al. 2013](1310.3591v1_Rosin_MLMC-Coulomb-collisions.pdf), Dimits et al. 2013: [open copy](https://www.osti.gov/biblio/1227022) | Collisions with an area term. The gap exists in polar coordinates only; in Cartesian velocity it is 0.002%. |
| DC/DC converter, 0.70 / 0.32 / 0.57 | [Pahlajani 2016](1601.00843v1_Pahlajani_DCDC-converter-switching-noise.pdf), [Baranwal and Salapaka 2016](1604.04154v1_Baranwal_converter-control.pdf) | Converter models. The area does not pay here. |

## Numerics for these systems

| Paper | What it gives |
|---|---|
| [Lord et al. 2007, Strong integrators for linear SDEs](0708.2850v1_Lord_strong-integrators-linear-SDEs.pdf) | Magnus and Neumann schemes with areas: solvers to compare with on linear systems (fibre, qubit). |
| [Diamantakis and Woodfield 2025](2402.03026v2_Diamantakis_Levy-areas-Lagrangian-dynamics.pdf) | Discretisation with and without the area in fluid mechanics. |
| [Katsiolides et al. 2016, Atmospheric dispersion](1612.07717v2_Katsiolides_MLMC-atmospheric-dispersion.pdf) | Particles in turbulent wind, multilevel Monte Carlo. |

The SSFM paper's own benchmarks are the scalar toy problem dX = (X - X^3) dt + sqrt(beta(t)) dW, with beta
from 0.1 to 20, and image sampling. All have additive noise.
