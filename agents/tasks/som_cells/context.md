Experiment: a Self-Organizing Map (SOM) trained on 569 tissue samples of breast tumours, 212
malignant and 357 benign. 30 measurements of the cell nuclei per sample (radius, texture,
concavity, ...; mean, standard error and worst value of each), z-scored. The diagnosis is only
used to judge the map. This is an exercise in method, not medical advice.

Baseline setup (the defaults of cells_lab):
- 9 x 6 grid (54 nodes), weights start as random data rows (init="data")
- 12,000 steps, one random sample per step, Gaussian neighbourhood
- alpha decays exponentially 0.5 -> 0.02, sigma decays exponentially 4.0 -> 0.5
- seed 11

Baseline results (seed 11):
- quantisation error (QE, mean distance sample -> best node): 2.6338
- topographic error (TE, 1st and 2nd best node not neighbours): 0.0633
- nodes used: 54 of 54
- purity (share of samples matching the most frequent diagnosis of their node): 0.9525

One training run takes a few milliseconds, so experiments with hundreds of seeds are cheap.
