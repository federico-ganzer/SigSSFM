# Rules fixed before any network was given the area (2026-12-26 22:14 UTC)

Tuning so far used only the SSFM baseline (3 Legendre coefficients per channel, curl weight, tuning seed 100). No area arm has been trained or scored.

Setting. State dX = (X - X^3) dt + dW in 2-D, X0 ~ N(0, I), time 0 to 1. Log-weight dw = b.dW - |b|^2/2 dt. Curl case b = (-tanh x2, tanh x1); gradient case b = (tanh x1, tanh x2).
Error. Root mean square of (w from the map - w from a 1,024-step solver on the same noise) at time 1, on 200,000 fresh test paths.

Arms, by number of noise inputs: 2 coefficients + area (5), 3 coefficients = SSFM (6), 3 coefficients + area (7), 4 coefficients (8).
Seeds 0-4 for every arm. Same loss (SSFM's, Euler small step), network sizes, steps and random numbers in all arms.

Smallest possible curl error, from nested simulation without a network, at 2 and 4 steps:
SSFM 0.190, 0.132; 4 coefficients 0.159, 0.111; 3 + area 0.034, 0.016; 2 + area 0.048, 0.022.

R1 continue: curl case, mean over seeds of error(3 + area)/error(SSFM) is at most 0.75 at 2 steps and at 4 steps.
R2 stop: error(4 coefficients) is at most 1.1 x error(3 + area) at 2 steps or at 4 steps.
R3 control: the test fails as a test of the area if, in the gradient case, the mean ratio error(3 + area)/error(SSFM) is below 0.9 with a 95% interval that excludes 1, at 2 or 4 steps.
R4 averages: prediction: SSFM's average weight E[e^w] (exact value 1) is low by about 3.6% and 1.8% at 1 and 2 steps; the area removes this, and so does adding half the missing variance in closed form without the area. If the closed form is within 0.005 of the area arm at 1 and 2 steps, plain FK averages do not need the area.
R5 paired use: prediction: the variance of e^w(map) phi(X map) - e^w(fine) phi(X fine) on shared noise is at least 2 times lower with the area than for SSFM, with or without the closed form, at 2 and 4 steps, for phi = 1 and phi = X1.

Not part of the decision: a second-order small step for the weight (seeds 0-2); hiding the area at test time.
Intervals: 95% t intervals over seeds of the log ratio.
