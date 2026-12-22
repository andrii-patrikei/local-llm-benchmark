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

One training run takes a few milliseconds, so experiments with hundreds of seeds
and many step counts, grid sizes or decay settings are cheap.
