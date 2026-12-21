Experiment: a Self-Organizing Map (SOM) trained on the iris data set
(150 samples, 3 species: setosa, versicolor, virginica; 4 features z-scored).

Baseline setup (from a verified benchmark run):
- 8 x 5 grid (40 nodes), weights start as random data rows (init="data")
- 10,000 steps, one random sample per step, Gaussian neighbourhood
- alpha decays exponentially 0.5 -> 0.01, sigma decays exponentially 3.0 -> 0.5
- seed 42

Baseline results (seed 42):
- quantisation error (QE, mean distance sample -> best node): 0.3706
- topographic error (TE, 1st and 2nd best node not neighbours): 0.0267
- nodes used: 35 of 40
- purity (share of samples matching their node's majority species): 0.9667

One training run takes about 0.3 seconds, so experiments with many seeds,
step counts, grid sizes or decay settings are cheap.

Established findings (tested by the team over many seeds; build on them, do not
propose them again):
- With 10,000 steps the starting weights are forgotten: init="normal" gives a
  bit-identical map to init="data", init="uniform" the same map mirrored, so QE,
  TE, purity and nodes used are identical per seed. Init only matters for very
  short training (a few hundred steps).
- Seeds differ a lot: at baseline TE ranges from 0 to about 0.047 across seeds,
  mean about 0.016. Seed 42 (TE 0.0267) is above average. Compare settings on
  the same seeds, never against seed 42's numbers alone.
- A final sigma of 1.0 instead of 0.5 lowers TE (about 0.016 -> 0.002, 30 seeds)
  but raises QE (about 0.37 -> 0.48): a trade-off, not a free improvement.
- A 10x4 grid instead of 8x5 (both 40 nodes): no consistent TE difference over
  30 seeds.
