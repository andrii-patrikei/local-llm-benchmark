Established findings (tested by the team over many seeds; build on them, do not
propose them again). Those marked [1,000] were rechecked with 1,000 seeds per setting
on Dec 21. All three "no difference" findings from 30 to 40 seeds turned out to be
wrong: seeing no effect in a few seeds is not a finding.
- With 10,000 steps the starting weights are forgotten: init="normal" and "uniform"
  end in the same map as init="data" up to a mirror flip, so QE, TE, purity and nodes
  used are identical per seed [1,000]. Init only matters for very short training (a
  few hundred steps).
- Seeds differ a lot: at baseline TE ranges from 0 to 0.060 across seeds, mean 0.017,
  and it is exactly 0 in 20% of them [1,000]. Seed 42 (TE 0.0267) is above average.
  Compare settings on the same seeds, never against seed 42's numbers alone.
- A final sigma of 1.0 instead of 0.5 lowers TE (0.017 -> 0.002) but raises QE
  (0.37 -> 0.48): a trade-off, not a free improvement [1,000].
- CORRECTED: a 10x4 grid instead of 8x5 (both 40 nodes) has a lower TE (0.0169 ->
  0.0127) and a slightly higher QE (+0.003) [1,000].
- Nodes used varies only 33 to 37 of 40 across seeds, is unrelated to TE (r 0.00) and
  weakly related to purity (r 0.26) [1,000].
- Unused nodes mostly lie outside the versicolor + virginica region (about 20%
  inside it vs 70% of used nodes, 25 seeds): they are not wasted at that boundary.
- CORRECTED: a wider starting sigma (5.0 instead of 3.0) lowers TE a little (-0.003)
  and raises purity a little (+0.003), at a higher QE (+0.012) [1,000]. Versicolor
  forms one connected region in 99.7% of seeds (99.5% with sigma 3.0).
- The QE/TE trade-off is robust: of 1,100 random mixes of start and final alpha and
  sigma none reached QE <= 0.39 with TE <= 0.008. Two seemed to on 24 seeds and fell
  back to TE 0.011 on 1,000 fresh ones: the best of many settings always looks too
  good, so confirm it on new seeds. With final sigma 1.0 nodes move MORE in the last
  1,000 steps, so low TE is not from nodes freezing.
- Final sigma 1.5: TE near 0, but QE +0.19 and purity -0.014 [1,000]; versicolor +
  virginica purity drops (0.942 -> 0.922, 25 seeds): wider is not better for them.
- More steps give clear diminishing returns in QE (one full training per length):
  500 / 2,000 / 5,000 / 10,000 / 20,000 steps give 0.506 / 0.433 / 0.395 / 0.372 /
  0.354, while TE rises from 0.004 to 0.022 [1,000].
- CORRECTED: a final alpha of 0.1 instead of 0.01 lowers QE (0.372 -> 0.331), doubles
  TE (0.017 -> 0.033) and raises purity a little but reliably (+0.003) [1,000]. Final
  alpha is a second knob on the same QE/TE trade-off.
- Classification errors are a versicolor/virginica boundary problem: 99.8% of 5,532
  mismatches, 68% of them virginica samples in versicolor nodes. The one exception is
  setosa sample 41 (0-based) [1,000].
- Critical period: if one species is no longer shown, the others take over its nodes,
  but not late in training. Of the nodes a species had for itself, share it still has
  after 2,000 steps without it (mean of the 3 species, 30 seeds; alpha and sigma held
  at that step's values): lesion at step 6,000: 0.13; 7,000: 0.34; 8,000: 0.63; 9,000:
  0.92; 10,000: 0.98 (without a lesion 0.94 to 0.99). The step number is not the cause:
  if sigma falls faster the map locks at about step 5,000 to 6,000, if it stops at 1.0
  the map is still half open at the end (0.54).
- What a map forgets can be calculated, with no fitted number (experiments/meanfield.py):
  while a class is missing, node k gets a total pull E_k = alpha * steps * (sum over nodes
  b of b's share of the remaining samples times h(k,b)) and moves the fraction
  1 - exp(-E_k) of the way to where the remaining samples pull it. For alpha up to 0.05
  this predicts the share of nodes kept in 359 conditions (5 data sets, 9 grids, 300 to
  20,000 steps) with R2 0.993; above that the jitter of single samples adds to it. The
  earlier rules, alpha * exp(-1/(2 sigma^2)) (wrong) and alpha * sigma^3 (threshold moves
  with grid size and duration), are special cases that fit only an 8x5 grid.
- Both knobs lock the map, sigma is the stronger one: on a finished map (alpha 0.01,
  sigma 0.5: 0.98) doubling sigma gives 0.51, alpha needs about 20x (0.42). Raising
  both a little adds up (alpha 0.05, sigma 0.7: 0.40).
- A species shown 4x as often wins about twice as many nodes (setosa 10 -> 21, 10 seeds).
- A finished map never settles at constant alpha: at sigma 0.5 the RMS distance it moves
  grows like alpha^0.5 (4x alpha: about 2.3x), 20 seeds. This holds for small alpha (0.01 to
  0.08); over alpha 0.001 to 1 the slope is flatter (about 0.37) and it is steeper at
  sigma 0.2 (about 0.58), 10 seeds: the square root is a local rule, not a law. The ratio alpha/sigma^2 does
  not control it: movement grows with both alpha and sigma.
- Maps from different seeds are mostly mirror images of one map: the best of 4
  reflections cuts the median RMS weight difference from about 1.5 to 0.21 (two sets
  of 20 seeds); a minority (10 to 27% of pairs) still differs by more than 0.25.
- Nodes are denser where samples are denser (20 seeds, clearly above chance), but the
  power-law exponent depends on how density is estimated (0.25 to 0.73): do not claim one.
- The empty nodes (about 5 of 40) sit together: in 17 of 20 seeds they form at most 2
  patches of touching nodes, against about 3 to 8% if they were placed at random.
- Misplaced flowers differ by species: a virginica in a non-virginica node is an unusual
  virginica (1.4 SD farther from its species' centre than correctly placed ones, 20 of 20
  seeds), but a misplaced versicolor is a typical versicolor (slightly closer, 12 of 17
  seeds). So the errors at the versicolor/virginica border are odd virginicas.
- Empty nodes sit inside the map, not at its edge: 24% are on the perimeter (55% expected
  by chance: 22 of 40 nodes) and none of 4,840 was a corner [1,000].
  Over half (111 of 199) have a petal length in the gap between setosa and the other two
  species, where no flower lies: many empty nodes are the wall between those districts.
- Petal length rises steadily along the LONG side of the grid (|r| about 0.96 with the row,
  only 0.06 with the column, stronger along the rows in every seed) [1,000]. Which end is
  setosa depends on the seed.
- Different seeds agree more when the final sigma is larger: median difference after the
  best mirror flip 0.22 / 0.15 / 0.09 / 0.05 for final sigma 0.5 / 0.8 / 1.0 / 1.3
  (40 seeds). It falls smoothly, with no peak near the locking point.
- A removed species leaves "ghosts" in the nodes nobody uses. 2,000 steps after versicolor
  is removed from a finished map, its former nodes that win no remaining flower are still
  nearest to the versicolor centre in 79 to 86% of cases (84% before); former nodes taken
  over by the other species rarely are (12 to 32%). 40 seeds, three alpha/sigma settings.
- Petal length also rises smoothly from the versicolor to the virginica district (median
  rank correlation 0.97, above 0.6 in 40 of 40 seeds). There is no wall between them:
  nodes with misplaced flowers have ordinary gaps to their neighbours (ratio 0.98).
- The default schedule stops too early for QE: 10,000 more steps at the final values
  (alpha 0.01, sigma 0.5) bring QE from 0.372 to 0.328, more than one 20,000-step run
  (0.354), at a higher TE (0.030) [1,000].
- Training on raw centimetres instead of z-scored data gives a higher purity (0.973
  against 0.963): z-scoring blows up the noisy sepal features [1,000; the reason is a guess].
