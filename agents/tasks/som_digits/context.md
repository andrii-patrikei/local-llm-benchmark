Experiment: a Self-Organizing Map (SOM) trained on 600 small images of handwritten digits, 60
of every digit 0 to 9. Every image has 8 x 8 = 64 pixels with grey values from 0 to 16; they are
the features (P00 to P77: row and column), z-scored. A few pixels at the edge are always 0. The
digit is only used to judge the map.

Baseline setup (the defaults of digits_lab):
- 10 x 8 grid (80 nodes), weights start as random data rows (init="data")
- 15,000 steps, one random sample per step, Gaussian neighbourhood
- alpha decays exponentially 0.5 -> 0.01, sigma decays exponentially 4.0 -> 0.7
- seed 3

Baseline results (seed 3):
- quantisation error (QE, mean distance sample -> best node): 4.6273
- topographic error (TE, 1st and 2nd best node not neighbours): 0.0117
- nodes used: 73 of 80
- purity (share of samples matching the most frequent digit of their node): 0.9383

One training run takes a few milliseconds, so experiments with hundreds of seeds are cheap.
