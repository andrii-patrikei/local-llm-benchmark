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
- Nodes used varies only 34 to 37 of 40 across seeds and is unrelated to TE
  (r about 0 over 60 seeds).
- Unused nodes mostly lie outside the versicolor + virginica region (about 20%
  inside it vs 70% of used nodes, 25 seeds): they are not wasted at that boundary.
- A wider starting sigma (5.0 instead of 3.0): versicolor still forms one
  connected region in 20/20 seeds, TE unchanged, QE slightly higher (+0.011).
- The QE/TE trade-off is robust: no tested mix of final sigma (0.75, 1.0, constant
  1.0) and alpha schedules reached QE <= 0.39 with TE <= 0.008. With final sigma
  1.0 nodes move MORE in the last 1,000 steps, so low TE is not from nodes freezing.
- Final sigma 1.5: TE near 0, but QE +0.20 and versicolor + virginica purity
  drops (0.942 -> 0.922, 25 seeds): wider is not better for separating them.
- More steps give clear diminishing returns in QE (one full training per length,
  20 seeds): 500 / 2,000 / 5,000 / 10,000 / 20,000 steps give about 0.51 / 0.43 /
  0.40 / 0.37 / 0.35, while TE rises from about 0.005 to 0.026.
- A final alpha of 0.1 instead of 0.01 lowers QE (about 0.372 -> 0.332, 40 seeds)
  but doubles TE (about 0.017 -> 0.033); purity does not change reliably. Final
  alpha is a second knob on the same QE/TE trade-off.
- Classification errors are a versicolor/virginica boundary problem: 232 of 233
  mismatches over 40 seeds, about two thirds of them virginica samples in
  versicolor nodes. The one exception is setosa sample 41 (0-based).
- Starting sigma 5.0 instead of 3.0 also has no hidden purity cost (40 seeds).
