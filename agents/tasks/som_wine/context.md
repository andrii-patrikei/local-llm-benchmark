Experiment: a Self-Organizing Map (SOM) trained on 178 Italian wines from the same region but
from three grape varieties (59, 71 and 48 wines). 13 chemical measurements per wine (alcohol, malic
acid, colour intensity, proline, ...), z-scored. The variety is only used to judge the map.

Baseline setup (the defaults of wine_lab):
- 7 x 6 grid (42 nodes), weights start as random data rows (init="data")
- 8,000 steps, one random sample per step, Gaussian neighbourhood
- alpha decays exponentially 0.4 -> 0.02, sigma decays exponentially 3.0 -> 0.6
- seed 7

Baseline results (seed 7):
- quantisation error (QE, mean distance sample -> best node): 1.8546
- topographic error (TE, 1st and 2nd best node not neighbours): 0.0112
- nodes used: 40 of 42
- purity (share of samples matching the most frequent variety of their node): 0.9775

One training run takes a few milliseconds, so experiments with hundreds of seeds are cheap.
