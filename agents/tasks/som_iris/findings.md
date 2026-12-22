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
- Critical period: if one species is no longer shown, the others take over its nodes,
  but not late in training. Of the nodes a species had for itself, share it still has
  after 2,000 steps without it (mean of the 3 species, 30 seeds; alpha and sigma held
  at that step's values): lesion at step 6,000: 0.13; 7,000: 0.34; 8,000: 0.63; 9,000:
  0.92; 10,000: 0.98 (without a lesion 0.94 to 0.99). The step number is not the cause:
  if sigma falls faster the map locks at about step 5,000 to 6,000, if it stops at 1.0
  the map is still half open at the end (0.54).
- What locks a finished map is alpha * sigma^3, not alpha or sigma alone (2,000 steps
  without one class, 8x5 grid, 20 seeds): equal values give equal shares kept (it explains
  97 to 99% of the variation on iris, wine and breast cancer); half locked near 0.0125 on
  all three. An earlier guess, the pull on an adjacent node alpha * exp(-1/(2 sigma^2)),
  failed: at the same pull a large sigma keeps far less (spread up to 0.88).
  The threshold is NOT universal: it rises on bigger grids (iris 16x10 locks only at about
  4x the pull of 8x5) and falls with a longer lesion (neither the pull per step nor the
  total pull stays constant).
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
  by chance: 22 of 40 nodes) and none was ever a corner (60 seeds, and 40 other seeds).
  Over half (111 of 199) have a petal length in the gap between setosa and the other two
  species, where no flower lies: many empty nodes are the wall between those districts.
- Petal length rises steadily along the LONG side of the grid (|r| about 0.96 with the row,
  only 0.12 with the column, 20 + 40 seeds). Which end is setosa depends on the seed.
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
