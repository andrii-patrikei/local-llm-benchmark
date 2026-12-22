# Improvement run 20261222-144001

306 ideas in 121.5 minutes (44 of the models per hour), 3 agents, ideas by coder, dice. Start 0.8872, best now 0.9392 (search seeds; this number is optimistic, --final is the honest one). Processor: limit 4.6 GHz, really 4.37 GHz on average, 73 °C on average, 89 °C at most.

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 90 | 77 | 13 | 2 | +0.0498 |
| dice (random settings) | 216 | 216 | 7 | 0 | +0.0029 |

## Who had the good ideas in this run?

| Team | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| lit | 18 | 5 | 13 | **1** (8%) | 1 | -1.37 | +0.23 |
| math | 18 | 5 | 13 | **1** (8%) | 1 | -0.10 | +4.98 |
| all experts | 90 | 20 | 67 | **2** (3%) | 2 | -1.15 | +4.98 |
| arch | 18 | 5 | 13 | **0** (0%) | 0 | -0.94 | +0.03 |
| bio | 18 | 2 | 15 | **0** (0%) | 0 | -0.85 | +0.09 |
| general | 34 | 11 | 23 | **0** (0%) | 0 | -1.01 | +0.26 |
| phys | 18 | 3 | 13 | **0** (0%) | 0 | -2.26 | +0.03 |

Do not rank yet: one team has only 13 built ideas.

Hit: better than the best method of that moment on the search seeds, and again on up to 20 fresh seeds by more than two standard errors. An idea without any effect passes in 1 of 100 cases. Gains are points on the search seeds. All runs together: experts.md in the results.

| Role | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| math_information | 2 | 0 | 2 | **1** (50%) | 1 | +4.98 | +4.98 |
| lit_metaphor | 6 | 3 | 3 | **1** (33%) | 1 | -0.06 | +0.23 |
| arch_centres | 6 | 0 | 6 | **0** (0%) | 0 | -0.98 | -0.03 |
| arch_city | 6 | 3 | 3 | **0** (0%) | 0 | -1.47 | +0.00 |
| arch_engineer | 6 | 2 | 4 | **0** (0%) | 0 | -0.33 | +0.03 |
| bio_cells | 2 | 1 | 1 | **0** (0%) | 0 |  | |
| bio_complexity | 4 | 0 | 3 | **0** (0%) | 0 | -0.99 | -0.06 |
| bio_endocrinologist | 2 | 0 | 2 | **0** (0%) | 0 | -0.39 | -0.06 |
| bio_ethologist | 2 | 0 | 2 | **0** (0%) | 0 | -2.99 | -2.49 |
| bio_evolution | 2 | 1 | 1 | **0** (0%) | 0 | +0.00 | +0.00 |
| bio_movement | 2 | 0 | 2 | **0** (0%) | 0 | -0.39 | +0.09 |
| bio_neuroscientist | 4 | 0 | 4 | **0** (0%) | 0 | -0.15 | +0.00 |
| general | 34 | 11 | 23 | **0** (0%) | 0 | -1.01 | +0.26 |
| lit_narrators | 6 | 1 | 5 | **0** (0%) | 0 | +0.00 | +0.03 |
| lit_translator | 6 | 1 | 5 | **0** (0%) | 0 | -2.98 | -0.26 |
| math_dynamics | 4 | 2 | 2 | **0** (0%) | 0 | +0.06 | +0.06 |
| math_geometry | 4 | 1 | 3 | **0** (0%) | 0 | -2.71 | +0.58 |
| math_graphs | 4 | 0 | 4 | **0** (0%) | 0 | -0.11 | -0.06 |
| math_robust | 4 | 2 | 2 | **0** (0%) | 0 | -0.10 | -0.06 |
| phys_matter | 6 | 1 | 5 | **0** (0%) | 0 | -1.05 | -0.12 |
| phys_measurement | 6 | 2 | 4 | **0** (0%) | 0 | -0.70 | -0.26 |
| phys_statistical | 6 | 0 | 4 | **0** (0%) | 0 | -6.36 | +0.03 |

Do not rank yet: one role has only 1 built ideas.

| Part | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| distance | 14 | 3 | 11 | **1** (9%) | 1 | -0.40 | +0.58 |
| features | 22 | 8 | 14 | **1** (7%) | 1 | -0.15 | +4.98 |
| groups | 24 | 6 | 18 | **0** (0%) | 0 | -4.06 | +0.00 |
| links | 16 | 2 | 14 | **0** (0%) | 0 | -0.50 | +0.12 |
| placing | 14 | 5 | 7 | **0** (0%) | 0 | -0.74 | +0.06 |
| training | 13 | 2 | 11 | **0** (0%) | 0 | -0.30 | +0.00 |
| voting | 21 | 5 | 15 | **0** (0%) | 0 | -0.37 | +0.26 |

Do not rank yet: one part has only 7 built ideas.

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 105 | vote_links with maps=20, size=7, passes=200, features limited to 1.5 sd | dice | 1 | +0.0014 | +0.0010 (0.0012) | 21 / 14 | no |
| 106 | Normalize node occupancy before building votes | bio_neuroscientist | 0 | dropped by the agent after its own tests | not run |  | no |
| 107 | Drop maps with too-spread winner distribution | bio_neuroscientist | 1 | +0.0000 | not run |  | no |
| 108 | Diffuse vote matrix before spectral cut | phys_matter | 1 | -0.0347 | not run |  | no |
| 109 | Longer maps with decaying learning rate | phys_matter | 1 | -0.0069 | not run |  | no |
| 110 | Size-corrected spectral cut on vote matrix | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 111 | Weight maps by link-matrix consistency | general | 1 | +0.0003 | +0.0000 (0.0001) | 3 / 3 | no |
| 112 | Per-feature scaling by within-child variance | lit_translator | 1 | -0.0026 | not run |  | no |
| 113 | Merge crawling via mutual nearest neighbors | lit_translator | 1 | -0.1250 | not run |  | no |
| 115 | vote_links with maps=20, size=6, passes=50, features limited to 2 sd | dice | 1 | +0.0000 | -0.0003 (0.0011) | 11 / 16 | no |
| 116 | Alternate Manhattan and Euclidean distances across maps | arch_engineer | 1 | -0.0055 | not run |  | no |
| 123 | vote_links with maps=30, size=7, passes=200, features limited to 1.5 sd | dice | 1 | +0.0029 | +0.0004 (0.0014) | 13 / 13 | no |
| 124 | Boost weakest inter-node links before spectral cut | arch_engineer | 1 | +0.0003 | -0.0005 (0.0004) | 4 / 10 | no |
| 125 | Cut 6, split the tightest group | general | 1 | -0.1117 | not run |  | no |
| 132 | vote_links with maps=30, size=8, passes=200, features limited to 1.5 sd | dice | 1 | +0.0000 | -0.0006 (0.0011) | 8 / 10 | no |
| 133 | Split-tie refinement of final groups | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 134 | Average prototypes over last third of passes | math_dynamics | 0 | dropped by the agent after its own tests | not run |  | no |
| 135 | Use element-wise median across map vote matrices | math_dynamics | 1 | +0.0006 | -0.0002 (0.0005) | 8 / 10 | no |
| 138 | vote_links with maps=10, size=6, passes=100, features limited to 2 sd | dice | 1 | +0.0006 | +0.0003 (0.0008) | 19 / 20 | no |
| 139 | Density-aware mutual-kNN pre-cut | math_geometry | 2 | -0.0599 | not run |  | no |
| 140 | Shared-neighbour Jaccard on vote matrix | math_geometry | 0 | dropped by the agent after its own tests | not run |  | no |
| 144 | Rank maps by cross-map agreement, keep top half | lit_narrators | 1 | -0.0003 | not run |  | no |
| 145 | Add second-best node votes to link matrix | lit_narrators | 1 | +0.0003 | +0.0001 (0.0002) | 3 / 2 | no |
| 152 | vote_links with maps=30, size=7, passes=100, features limited to 1.5 sd | dice | 1 | +0.0020 | +0.0006 (0.0011) | 19 / 17 | no |
| 153 | Subtract common-mode baseline from vote matrix | phys_measurement | 1 | -0.0026 | not run |  | no |
| 154 | Precision-weighted group count by eigengap | phys_measurement | 1 | -0.0171 | not run |  | no |
| 155 | Subtract the protocol-position signature | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 164 | Anchor crawling cluster by its double size | arch_centres | 1 | -0.0006 | not run |  | no |
| 168 | Soft boundary by distance blending | arch_centres | 1 | -0.0003 | not run |  | no |
| 175 | Node-space spectral cut, no row push | general | 1 | -0.0046 | not run |  | no |
| 177 | vote_links with maps=20, size=6, passes=100, features limited to 2 sd | dice | 1 | +0.0000 | +0.0012 (0.0008) | 25 / 18 | no |
| 178 | Crawl-pair antisymmetry as extra feature | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 179 | Decorrelate maps with distinct feature subsets | bio_complexity | 1 | -0.0283 | not run |  | no |
| 180 | Amplify crawling's double-recording redundancy | bio_complexity | 1 | -0.0009 | not run |  | no |
| 181 | Residual-aware row refinement after node cut | lit_metaphor | 1 | -0.0040 | not run |  | no |
| 182 | Weaken diagonal boost proportional to node spread | lit_metaphor | 1 | +0.0000 | not run |  | no |
| 192 | Cross-map covariance weighting in vote matrix | phys_statistical | 1 | -0.0003 | not run |  | no |
| 202 | Adaptive group count from spectral energy gap | phys_statistical | 2 | -0.1907 | not run |  | no |
| 208 | vote_links with maps=10, size=7, passes=400, features limited to 1.5 sd | dice | 1 | +0.0009 | -0.0001 (0.0013) | 14 / 20 | no |
| 209 | Boost crawling pair similarity in vote | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 214 | vote_links with maps=20, size=7, passes=400, features limited to 1.5 sd | dice | 1 | +0.0023 | -0.0004 (0.0012) | 12 / 12 | no |
| 215 | Drop features with lowest between-group variance | general | 1 | -0.0020 | not run |  | no |
| 216 | Nearest-prototype tiebreak for test rows | arch_city | 1 | -0.0003 | not run |  | no |
| 219 | Winsorize before computing standardization sd | math_robust | 1 | -0.0014 | not run |  | no |
| 227 | Trim extreme eigenvector rows before k-means | math_robust | 1 | -0.0006 | not run |  | no |
| 237 | Segment-wise cadence regularity features | bio_movement | 1 | -0.0087 | not run |  | no |
| 244 | Asymmetry-aware distance weighting | bio_movement | 1 | +0.0009 | +0.0004 (0.0011) | 13 / 16 | no |
| 247 | vote_links with maps=20, size=7, passes=100, features limited to 1.5 sd | dice | 1 | +0.0000 | +0.0008 (0.0015) | 20 / 12 | no |
| 251 | Per-pass feature dropout within each map | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 252 | Neighbourhood-mean augmentation of each segment | lit_translator | 1 | -0.0136 | not run |  | no |
| 261 | Scale diagonal boost by node occupancy | general | 1 | +0.0012 | -0.0002 (0.0004) | 7 / 8 | no |
| 275 | vote_links with maps=20, size=8, passes=400, features limited to 1.5 sd | dice | 1 | +0.0003 | -0.0015 (0.0012) | 9 / 21 | no |
| 276 | Amplify top discriminative features before clustering | bio_ethologist | 1 | -0.0249 | not run |  | no |
| 277 | Cosine distance on feature profiles in map | bio_ethologist | 1 | -0.0350 | not run |  | no |
| 278 | Degree-corrected spectral embedding | math_graphs | 1 | -0.0011 | not run |  | no |
| 282 | Sparsify vote matrix before spectral cut | math_graphs | 0 | dropped by the agent after its own tests | not run |  | no |
| 286 | Manhattan/Euclidean split with independent link matrices | arch_engineer | 0 | dropped by the agent after its own tests | not run |  | no |
| 294 | Independent bootstrap sampling per map | general | 1 | -0.0029 | not run |  | no |
| 302 | Rank-normalize occupancy vs. link counts separately | general | 1 | +0.0012 | +0.0006 (0.0005) | 18 / 15 | no |
| 307 | Perturb starting positions for map diversity | phys_matter | 1 | -0.0049 | not run |  | no |
| 308 | vote_links with maps=10, size=7, passes=100, features limited to 1.5 sd | dice | 1 | +0.0000 | -0.0001 (0.0014) | 14 / 13 | no |
| 309 | Stability selection for group count | bio_evolution | 1 | +0.0000 | not run |  | no |
| 318 | Within-child averaging before voting | phys_measurement | 1 | -0.0058 | not run |  | no |
| 329 | Greedy vote-based repair of test rows | arch_centres | 2 | -0.0006 | not run |  | no |
| 331 | Two-level plan: refine weakest boundary | arch_centres | 1 | -0.0127 | not run |  | no |
| 352 | Regularity-normalized vote matrix before spectral cut | general | 1 | -0.0035 | not run |  | no |
| 358 | Nearest-neighbour vote for uncertain test rows | general | 1 | +0.0026 | not run |  | no |
| 363 | Two-pass placement with boundary refinement | lit_narrators | 1 | +0.0000 | not run |  | no |
| 365 | Soft probabilistic assignment to map nodes | math_information | 0 | dropped by the agent after its own tests | not run |  | no |
| 374 | Decorrelate features by whitening rotation | math_information | 1 | +0.0498 | +0.0155 (0.0038) | 39 / 11 | **yes** |
| 379 | Split groups at high-betweenness bridge nodes | arch_city | 1 | +0.0000 | not run |  | no |
| 380 | Use link-based node similarity directly | lit_metaphor | 1 | +0.0023 | +0.0014 (0.0004) | 23 / 7 | **yes** |
| 381 | Shortest-boundary label refinement of the cut | phys_statistical | 0 | dropped by the agent after its own tests | not run |  | no |
| 382 | Add co-fluctuation term to the vote graph | phys_statistical | 1 | +0.0003 | -0.0001 (0.0001) | 0 / 1 | no |
| 383 | Leave-one-out child mean subtraction | bio_cells | 0 | dropped by the agent after its own tests | not run |  | no |
| 384 | Use Manhattan distance for final test placement | general | 1 | +0.0006 | -0.0005 (0.0006) | 8 / 9 | no |
| 385 | Node-majority vote for ambiguous test rows | general | 1 | crashed | not run |  | no |
| 386 | Crawling consistency score as extra feature | lit_translator | 1 | -0.0032 | not run |  | no |
| 387 | Rank-average Manhattan and Euclidean in map | lit_translator | 1 | -0.0046 | not run |  | no |
| 388 | Mixed grid sizes across maps | arch_engineer | 1 | -0.0046 | not run |  | no |
| 389 | Conductance-aware spectral cut via random walks | phys_matter | 1 | -0.0012 | not run |  | no |
| 390 | High-pass filter on vote matrix edges | phys_matter | 1 | -0.0046 | not run |  | no |
| 391 | Local scaling of distances in map training | math_geometry | 1 | +0.0058 | +0.0006 (0.0014) | 14 / 13 | no |
| 392 | Tissue-specific gain on each feature block | bio_endocrinologist | 1 | -0.0072 | not run |  | no |
| 393 | Centre the embedding at the origin before k-means | bio_endocrinologist | 1 | -0.0006 | not run |  | no |
| 394 | Increase map passes to 400 in vote loop | general | 1 | -0.0058 | not run |  | no |
| 395 | Reduce to 10 maps, keep size 7 | general | 1 | -0.0035 | not run |  | no |
| 396 | Inverse-frequency row resampling in maps | general | 1 | -0.0035 | not run |  | no |
| 397 | Hierarchical cut: thick for dense, thin for sparse | arch_centres | 1 | -0.0443 | not run |  | no |
| 398 | Seed-diverse maps for structural variety | arch_centres | 1 | -0.0003 | not run |  | no |
| 399 | Downweight rows with low cross-map co-assignment consistency | lit_narrators | 0 | dropped by the agent after its own tests | not run |  | no |
| 400 | Neighborhood-consistency refinement of test assignments | lit_narrators | 0 | dropped by the agent after its own tests | not run |  | no |
| 401 | Rank-normalize node profiles before the correlation | phys_measurement | 1 | -0.0026 | not run |  | no |
| 402 | Two-phase training with replayed consolidation | bio_neuroscientist | 1 | -0.0043 | not run |  | no |
| 403 | Surround inhibition on the node link matrix | bio_neuroscientist | 1 | -0.0003 | not run |  | no |
| 404 | Quantile-transform each feature before whitening | general | 3 | crashed | not run |  | no |
| 405 | Multi-projection spectral ensemble with consensus | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 406 | Nine groups then merge by mutual reachability | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 407 | Landmark-based assignment via frequent waypoints | arch_city | 1 | -0.0437 | not run |  | no |
| 408 | Degree-balanced spectral embedding via normalization | math_graphs | 1 | -0.0014 | not run |  | no |
| 409 | Sharpen test placement by removing strong self-links | math_graphs | 1 | -0.0006 | not run |  | no |
| 410 | Decouple map exploration with per-map row shuffling and jitter | bio_complexity | 1 | -0.0006 | not run |  | no |

Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.

- **Normalize node occupancy before building votes**: Built: a copy of vote_links (maps=20, size=7, passes=200, clip ±2) in which each training segment's vote in the connectivity matrix C is scaled by 1/occ[best node] (occ = bincount of best-node assignments), so node influence is equalized before the spectral embedding. Tested locally on rqa and autocorr, seeds 1-2: identical accuracy to the baseline (rqa 0.8032 vs 0.8032, autocorr 0.9653 vs 0.9653,
- **Drop maps with too-spread winner distribution**: Built: vote_links-style ensemble of 30 short robust 7x7 maps, but each map's vote is skipped when its winner occupancy (fraction of nodes with >=1 training segment) is below 0.60, with an unfiltered fallback if nothing survives.

What the scores say: identical to the current best — mean 0.8872, rqa 0.8108 (+0.0000), autocorr 0.9635 (+0.0000), children better/worse 3/3. The filter is a no-op.

Most
- **Diffuse vote matrix before spectral cut**: Built the diffusion variant of vote_links: after summing the per-map normalized link matrices into S, applied 5 steps of S2 = 0.5*S2 + 0.5*D^-1*A*S2 (A = binary adjacency S>0), then used S2 for top_vectors and the spectral k-means cut (test rows projected from raw T through the diffused eigenbasis). Local check on rqa seed 1: 0.759 vs 0.806 baseline; probing fewer/milder steps gave 0.810 (1 step, 
- **Longer maps with decaying learning rate**: I rebuilt vote_links (20 maps, size=7) with each map trained for passes=2000 and alpha=(0.10, 0.005) instead of passes=200 with the default (0.05, 0.01). On a single rqa split it looked promising (0.854 vs 0.771 for the current best), but the scorer on the real folds says it is slightly worse: mean 0.8802 vs best 0.8872 (−0.0069, SE 0.0033), with rqa −0.0127 and autocorr −0.0012 (neutral). The lar
- **Size-corrected spectral cut on vote matrix**: Built the "size-corrected spectral cut on vote matrix" idea. As specified (8 groups, then a 9-cluster split, merged back to 8) it is illegal: the scorer enforces at most 7 groups and raised ValueError ("at most 7 groups, numbered from 0"), confirmed empirically. The closest feasible adaptation of the same mechanism — base 6 spectral clusters on the vote embedding, split any cluster exceeding 1.6x 
- **Weight maps by link-matrix consistency**: Built: re-implemented vote_links (20 maps, 7x7, 200 passes, clip ±2) replacing the equal average with weighted maps, where each map's weight is the fraction of its normalized link-matrix mass lying between nodes that have >5 training assignments, normalized across maps (w_i = score_i / sum). Results: scorer mean 0.8874 vs best 0.8872 (+0.0003, rqa +0.0000, autocorr +0.0006) — a tie, well under the
- **Per-feature scaling by within-child variance**: Built: best.py (vote_links, 20 maps, 7x7, 200 passes) with one added step — after clipping, divide every column of Ztr and Zte by its across-child sd (col_sd = Ztr.std(0, ddof=1), +1e-9).

Scores: mean 0.8845 vs best 0.8872 (-0.0026); rqa 0.8056 (-0.0052), autocorr 0.9635 (+0.0000). Both differences are at or below the 0.005 "says nothing" line, i.e. the change does nothing.

Reason (verified, not
- **Merge crawling via mutual nearest neighbors**: Built the proposed method: after vote_links (maps=20, size=7, passes=200), find group pairs whose combined training size exceeds 100, pick the one with the smallest Manhattan centroid distance, merge it, and reassign test rows to the nearest merged centroid. Scored mean 0.7622 vs best 0.8872 (−0.125, worse on all 53 children; rqa −0.127, autocorr −0.123).

Why it fails: the central premise is fals
- **Alternate Manhattan and Euclidean distances across maps**: Built: vote_links reimplemented with 20 maps of which the first 10 use robust=True (Manhattan winner, clipped pull) and the last 10 use robust=False (Euclidean winner, full pull); size=7, passes=200, clip at 2 sd, and the S/T/top_vectors/kmeans reading identical to best.py. Tested first on rqa/autocorr seeds 1-2 locally (mixed 0.799/0.964 vs best 0.803/0.965), then with the official scorer: mean 0
- **Boost weakest inter-node links before spectral cut**: Built the idea: a two-pass version of vote_links (20 maps, size 7, 200 passes) that aggregates the raw node-link counts L over all maps, takes the median of non-zero entries, and triples every weak inter-node link (L < median, off-diagonal) before building the normalized vote matrices S and T for the spectral cut. Local diagnostics on rqa and autocorr gave identical accuracies to the baseline on t
- **Cut 6, split the tightest group**: Built: vote_links (maps=20, size=7, passes=200) with the spectral cut reduced from 7 to 6 groups, then the group with the smallest mean within-group squared Euclidean distance (on clipped standardized rows) split by k-means with k=2 in the spectral embedding, test rows assigned to the nearer half-centroid. Score: mean 0.7755 vs best 0.8872 — rqa 0.7274 (-0.083), autocorr 0.8235 (-0.140), 1/53 chil
- **Split-tie refinement of final groups**: Built: split-tie refinement on top of vote_links(20 maps, size 7, passes 200) on clipped features. After the groups exist, 3 rounds: training-row distances to each group centroid, rows tied with >=2 groups within 15% of the nearest distance form boundary set B (~50 rows/fold), and for every group pair with >=3 boundary rows a k=2 kmeans is run on those boundary rows and the rows reassigned to the 
- **Average prototypes over last third of passes**: Built: a version of vote_links (maps=20, size=7, passes=200, clip ±2) whose train_map accumulates W every pass from the halfway point and returns the time-average instead of the final W. Since som_core intercepts the loop, I wrote a pure-NumPy replica and verified it reproduces the C train_map exactly (max diff 0.0). Tests on rqa seed 1: averaged vs final prototypes differ (mean |Δ| 0.13, ~15% of 
- **Use element-wise median across map vote matrices**: Built: same as best.py (20 robust 7x7 maps, vote_links style) but aggregating the normalized vote matrices Q_i with the element-wise median instead of the mean, then identical spectral reading (top_vectors + kmeans + test projection). Checks: runs in ~21 s, deterministic, 7 groups. Local check on rqa/autocorr seed 1: median 0.7986 vs best 0.8056 on rqa, identical on autocorr. Official score: mean 
- **Density-aware mutual-kNN pre-cut**: Built the density-aware mutual-kNN pre-cut exactly as specified: vote-map similarity S (20 maps, size 7, passes 200, clipped at ±2), mutual 7-NN graph, connected components, merge smallest components by centroid distance until 7 groups, test rows assigned to the nearest component centroid. Local check on rqa (seed 1, folds 0–3) gave 0.63–0.77 vs 0.80 for the baseline; the official scorer confirms 
- **Shared-neighbour Jaccard on vote matrix**: Built a Jaccard variant of the current best vote_links method: before spectral clustering, each row of the training voting matrix S is replaced by a top-10-neighbor Jaccard matrix J = MM^T/(20 - MM^T) over binary neighbor sets, and the test-row matrix T is turned the same way against training rows. Tested on 6 folds of rqa and autocorr via run_python (never used a score call): the Jaccard version 
- **Rank maps by cross-map agreement, keep top half**: Built: vote_links-style ensemble of 20 short robust 7x7 maps; for each map computed a consistency score (Pearson correlation between its normalized link matrix Q_i and the mean Q of the other 19), ranked the maps, dropped the bottom 10, and built S and T from the top 10 only.

Scores: official scorer gave mean 0.8869 vs best 0.8872 (-0.0003, se 0.0012, 8/9 children better-or-worse); rqa +0.0000, a
- **Add second-best node votes to link matrix**: Built the idea: in the 20-map vote_links (size 7, passes 200, clipped to ±2), each map's link matrix C was extended with a secondary matrix C2 counting (second-best, third-best) node co-occurrences at weight 0.3, before the symmetric normalization into Q and the spectral cut of the 384x384 segment similarity. Verified it is not a silent bug: C2 is nonzero, ~79% of its mass overlaps pairs already i
- **Subtract common-mode baseline from vote matrix**: Built: a copy of the current best vote_links method (20 robust maps of size 7, 200 passes, clipped features) with one change — before top_vectors and before the test-row projection, the summed vote matrices S and T had their per-row mean subtracted (common-mode baseline removed) and negatives clipped to zero. Scores: mean 0.8845 vs best 0.8872 on the same seeds (−0.0026, within noise but negative;
- **Precision-weighted group count by eigengap**: Built the eigengap group-count idea: inside the 20-map vote_links pipeline (maps=20, size=7, passes=200, clip ±2), computed S as usual, took the top-10 eigenvalues of S, and chose the number of groups as the largest drop in the descending spectrum (standard eigengap heuristic, clipped to [2,7]), instead of hard-coded 7.

Scores: mean 0.8701 vs best 0.8872 (−0.0171, well above the 0.005 noise level
- **Subtract the protocol-position signature**: Idea: subtract a per-position protocol signature from each segment before the unchanged vote_links clustering.

What I found (no score call spent — the idea cannot be faithfully implemented and is empirically harmful):

1) Not implementable. The cluster() function only sees Ztr/Zte; it is not given child identity, the scorer shuffles rows, and it is forbidden to guess child grouping or use row num
- **Anchor crawling cluster by its double size**: Built: the current best vote_links (20 maps, size 7, 200 passes) with one change at the final test-assignment step — each k-means centre is multiplied by sqrt(group_size / median_group_size) before the nearest-centre assignment, so larger (more established) groups claim more territory.

Scores: mean 0.8866 vs best 0.8872 (-0.0006; rqa -0.0006, autocorr -0.0006). This is below the 0.005 noise level
- **Soft boundary by distance blending**: Built: a copy of vote_links (20 maps, size 7, 200 passes) whose test assignment step is softened — rows whose nearest-centroid squared distance is < 0.85x the second-nearest get shifted 10% toward the second centroid and the shifted point decides the group.

Findings: (1) The idea exactly as written is a no-op: "if after the shift the nearest centroid changes, keep the original nearest" can never 
- **Node-space spectral cut, no row push**: Built the node-space spectral cut: for each of 20 robust 7x7 maps, form the normalized link matrix C_i (links + diag(2*bincount(a))), take its top-7 eigenvectors and k-means them in node space to get lab_nodes, then vote rows by binary node-group equality (Srow, Trow), and finish exactly as vote_links does (top_vectors of Srow, kmeans, test projection via Trow). Tested both readings: the literal o
- **Crawl-pair antisymmetry as extra feature**: I built and tested the "crawl-pair antisymmetry" idea and concluded it cannot work, so I did not spend a score call on it.

What I found (all checked directly on the dev data, no labels used in any method):

1. Structural blocker: the idea requires per-child computation — identify each child's two crawling segments and build that child's crawl-difference direction. But cluster(Ztr, Zte, seed) rece
- **Decorrelate maps with distinct feature subsets**: Built: 20 robust maps (7x7, 200 passes) whose votes are summed exactly as in vote_links, but instead of all seeing the 27 features, maps 0-9 see a seed-dependent random half of the features (14 columns) and maps 10-19 the other half (13 columns); each half-map contributes its normalized link matrix Q via dist/links, S and T are averaged over 20, then spectral embedding + k-means and the same test-
- **Amplify crawling's double-recording redundancy**: Built: vote_links (20 short robust maps, size 7, 200 passes) with a pre-step that runs a quick kmeans_7, detects the doubled task (crawling) either as one oversized group (>=1.4x avg size, the intact case seen in autocorr) or as the closest group pair whose combined size is near 2x avg (the split case seen in rqa), then multiplies those training rows' entire row and column in the vote matrix S by 
- **Residual-aware row refinement after node cut**: Built: the current best (clip ±2, vote_links with 20 maps of size 7, 200 passes), plus one residual-aware refinement pass on the training rows. Because vote_links returns only labels, I rebuilt its internals from movement_lab primitives (train_map, links, top_vectors, kmeans, unit_rows) so the U-space embedding U, the k-means centres and the projected test rows V are available. Each training row t
- **Weaken diagonal boost proportional to node spread**: Built an adaptive diagonal boost for vote_links: each node's boost 2.0*bincount is scaled by (median_spread/actual_spread) when its mean row-to-prototype Manhattan distance exceeds 1.5x the median across used nodes. Result: scorer mean 0.8872, identical to best (+0.0000 on rqa 0.8108 and autocorr 0.9635; 0 children better, 0 worse) — a complete no-op. Likely reason: in the 7x7 map the spread of no
- **Cross-map covariance weighting in vote matrix**: Built the cross-map covariance weighting exactly as described: after the 20 short robust maps (size 7, 200 passes) each contributes its segment-level vote matrix Q_i; the mean S is multiplied by 1 + 0.5*(1 - V_i/maxV), where V_i is the variance of entry (i,j) across the 20 maps, so map-disagreed votes are attenuated and map-consistent ones amplified. Test rows keep the original unweighted projecti
- **Adaptive group count from spectral energy gap**: Built: the vote-links pipeline (20 short 7x7 robust maps, clipped at 2 sd) with the group count chosen adaptively — after building the vote matrix S, top_vectors(S, 11) gives the eigenvalues, m = argmax over m=5..10 of e[m-1]/e[m] (largest relative drop), m=6 bumped to 7, and k = min(m, 7) because the scorer allows at most 7 groups; k replaces the hardcoded GROUPS=7 in the spectral step and in the
- **Boost crawling pair similarity in vote**: Idea: "Boost crawling pair similarity in vote" — add a +0.3 bonus to the vote similarity S for each child's two crawling recordings, to merge crawling into one group and free a slot for bench/cone separation.

Result: NOT implementable as specified, so I did not score it. The idea's core step — "for each child, find the pair of segments that are the crawling recordings (the closest same-child pair
- **Drop features with lowest between-group variance**: Built: a two-pass version of vote_links. Pass 1 produces the initial 7 group labels; eta-squared (between-group / total variance) is computed per feature from those unsupervised labels; features with eta-squared < 0.5 are dropped (capped at 9), and the whole pipeline is re-run on the remaining features. The literal variant (fixed drop of the 9 lowest-eta features) was first tested with run_python 
- **Nearest-prototype tiebreak for test rows**: Built: vote_links (20 maps, 7x7, 200 passes) plus a nearest-prototype tiebreak. After the spectral test assignment, each map's nodes were labelled with the majority group of the training rows they hold; a test row whose assigned group was supported by fewer than 40% of the maps' best nodes was moved to the majority-best-node group (ties: larger training group, then lower index).

Scores: mean 0.88
- **Winsorize before computing standardization sd**: Built: in cluster(), winsorize Ztr columns at their 5th/95th percentiles, compute the mean/sd of the clipped data, standardize both Ztr and Zte with these, then clip to [-2,2] as before, and run the unchanged vote_links(maps=20, size=7, passes=200). Scores: mean 0.8857 vs best 0.8872 (-0.0014, standard error 0.0013; rqa -0.0029, autocorr 0.0000) — a neutral tie, below the 0.005 significance thresh
- **Trim extreme eigenvector rows before k-means**: Built a trimmed version of vote_links: after top_vectors on the voting similarity matrix, unit-normalized eigenvector rows, computed d_i = 1 - (U_unit[i] . v) with v the first right singular vector (sign fixed so the majority aligns), removed the 5% most distant rows (~22 of 432) before k-means, then assigned the removed rows to the nearest returned centre. Tested on 6 rqa folds first (mixed: 2 wi
- **Segment-wise cadence regularity features**: Built: vote_links (best.py, unchanged) applied to the 27 features extended by three per-row "cadence regularity" columns — peak-to-mean-deviation ratio, max−min range, and the count of sign changes in consecutive differences — the three columns standardized with the training mean/sd, then clipped at ±2. The raw acceleration series and the feature names are not available inside cluster(), so the de
- **Asymmetry-aware distance weighting**: Built: the best method (vote_links, 20 maps, size 7, 200 passes) with the 27 feature columns re-weighted before the Manhattan distance — the 9 selected columns multiplied by 1.5, the rest by 1.2 (relative ratio 1.25, as the idea specifies).

Key finding: the idea's selection criterion is degenerate and uncomputable. The data are already standardized per child, so the within-child variance of every
- **Per-pass feature dropout within each map**: Built per-pass feature dropout inside each map of vote_links: for every map, a new random 20-of-27 feature subset is drawn each pass; rows are projected to that subset for the winner search and only the selected prototype columns are updated (full 27-column prototypes kept, unselected columns get zero increment since the mask zeroes the error before clipping). After 200 passes, dist(Ztr,W)/dist(Zt
- **Neighbourhood-mean augmentation of each segment**: Built the neighbourhood-mean augmentation exactly as specified: for each row, 12 nearest neighbours in the original standardized Ztr (Manhattan), then an 81-feature representation [v, v−m, m], standardized on A itself, clipped to [−2, 2], fed into vote_links(maps=20, size=7, passes=200); test rows use neighbourhood means taken from Ztr. Local checks: rqa 0.791 vs best 0.806 over seeds 1–3; autocor
- **Scale diagonal boost by node occupancy**: Built: in each of the 20 maps of vote_links, replaced the fixed diagonal boost 2.0*bincount(a) with the occupancy-scaled boost 0.5 + 3.0*(n_i/max_n), keeping everything else (clip at 2, 20 maps, 7x7 size, 200 passes, spectral clustering of the segment graph).

Scores (score call, rqa + autocorr vs current best): mean 0.8883 vs 0.8872, +0.0012 — below the 0.005 threshold, so the difference says not
- **Amplify top discriminative features before clustering**: Built: before vote_links (maps=20, size=7, passes=200), ran kmeans_7-style kmeans on Ztr, computed per-feature between-group/within-group variance ratio, multiplied the top-10 discriminative columns by 3 and left the rest at 1, then ran vote_links on the weighted matrices. Score: mean 0.8623 vs best 0.8872 — clearly worse (-0.0249, SE 0.0053; 4 children better, 31 worse; rqa -0.034, autocorr -0.01
- **Cosine distance on feature profiles in map**: Built: the vote_links loop (20 maps, 7x7 grid, 200 passes) with every row L2-normalized to unit length before train_map, and winners/links computed with Euclidean distance on the unit rows (equivalent to cosine ranking), instead of Manhattan. Scored on rqa+autocorr, seeds 0-2: mean 0.8521 vs best 0.8872 (-0.035, SE 0.007). rqa was unchanged (-0.0006), but autocorr dropped sharply (-0.0694). The id
- **Degree-corrected spectral embedding**: Built: inside the 20-map vote of vote_links, the accumulated segment similarity S is re-normalized two-sided by its own degrees (S[i,j]/sqrt(d_i d_j), symmetrized) before top_vectors/kmeans; test rows projected the same way. Score on rqa+autocorr: mean 0.8860 vs best 0.8872, rqa -0.0029, autocorr +0.0006 — within noise (children better/worse 5/9). The idea does not help. Most likely reason (not te
- **Sparsify vote matrix before spectral cut**: Built the sparsified vote method: a copy of vote_links (20 maps, size 7, 200 passes) that, after accumulating the row-similarity matrix S and before top_vectors, keeps only the top 15% of nonzero entries (t = quantile(S[S>0], 0.85)), zeroes the rest, and rebuilds the diagonal as 2.0 × (count of nonzero off-diagonal entries per row); test matrix T and the rest of the pipeline unchanged. Local evalu
- **Manhattan/Euclidean split with independent link matrices**: Built the Manhattan/Euclidean split: 20 maps split into 10 robust (Manhattan) and 10 classical (Euclidean) maps, each half independently building its own link/similarity matrix S_half, its own top_vectors + k-means (labels_tr_A, labels_tr_B), and a 7x7 co-assignment matrix M; rows merged by cell with a row/column-margin tie-break, test rows via T_A/T_B projections.

Scores (rqa, seeds 0-1, folds 0
- **Independent bootstrap sampling per map**: Built: a variant of vote_links where each of the 20 robust 7x7 maps (size=7, passes=200) is trained on an independent random 80% subset of Ztr rows (seed 1000*seed+i, no replacement). Node-link similarity Q is computed on the subset; S accumulates votes only for rows in each map's subset and is normalized by the number of maps that covered each pair (instead of a constant 20); T accumulates test-r
- **Rank-normalize occupancy vs. link counts separately**: Built: replaced vote_links' fixed diagonal term 2.0 * occupancy and raw link counts with rank normalization — occupancies converted to ranks in [0,1] placed only on the diagonal, nonzero link-count entries converted to average ranks in [0,1], then each row of Q normalized by its row sum before voting across 20 maps. Everything else (clip ±2, 20 maps of size 7, spectral readout, k-means 7) kept fro
- **Perturb starting positions for map diversity**: Built the proposed change: inside the vote_links loop (20 maps, size 7, passes 200), each map i was trained on Ztr + delta with delta ~ N(0, 0.15^2) drawn from np.random.default_rng(1000*seed+i+99999), while all dist()/links() calls used the unperturbed Ztr; everything else identical to best.py. Ran fast (~1.7 s/fold, 7 groups). Score on rqa+autocorr: mean 0.8822 vs best 0.8872; rqa -0.0110 (clear
- **Stability selection for group count**: Built stability selection for the group count: 10 runs of the 20-map vote_links pipeline on random 70% subsamples of Ztr, mean silhouette (within minus between, normalized) accumulated for k=2..7 on the shared 7-dimensional spectral embedding with the same k-means, k* = argmax, then vote_links re-run on full Ztr with the spectral cut and k-means forced to k*.

Result: no change. Score returned mea
- **Within-child averaging before voting**: Built the within-child-averaging idea: find near-duplicate training rows via 7-nearest-neighbour pairs, greedily average matched pairs, run the 20-map vote_links on the reduced matrix, and map merged rows back to their average's group. Two deviations were forced by the data: (1) the proposed 0.3 Euclidean threshold finds ZERO pairs — in 27-d standardized space the nearest-neighbour distances start
- **Greedy vote-based repair of test rows**: Built the greedy vote-based repair of test rows: after vote_links, compute per-group medians Mtr of the 27 training features and reassign a test row only when its L1 distance to its assigned group's median exceeds 1.35x the best group's median. The original version (iterative passes, acceptance when <2% of rows change, "winning group not empty among already-reassigned rows") failed the scorer's pe
- **Two-level plan: refine weakest boundary**: Built the two-level boundary-refinement plan on top of the current best (vote_links, 20 maps, size 7): computed each row's margin to the second-nearest group centroid in unit-normalized (U) space, took the boundary zone (bottom 25%, threshold from training margins only so test rows stay row-independent), split every training group with boundary members into two sub-groups by 2-means on raw Ztr row
- **Regularity-normalized vote matrix before spectral cut**: Built the degree-regularized vote matrix: after averaging the 20 map votes into S, scaled rows/columns to target degree 7, symmetrized, clipped negatives, and passed R to top_vectors instead of S, keeping everything else of vote_links identical. Local check on 18 rqa folds: 0.7986 vs baseline 0.8032. Official score (rqa + autocorr): mean 0.8837 vs best 0.8872, rqa -0.0058, autocorr -0.0012, 8/18 c
- **Nearest-neighbour vote for uncertain test rows**: Built the idea exactly as specified: after vote_links (20 short 7x7 maps), each test row's Manhattan distance to its assigned training-group centroid is compared with the median of those distances; rows beyond the median are reassigned by majority vote of their 7 nearest training rows. It runs fast (~20 s for the full scorer run) and is deterministic. The scorer gave mean 0.8898 vs best 0.8872 (+0
- **Two-pass placement with boundary refinement**: Built the two-pass boundary refinement exactly as specified: run the current best (vote_links, 20 maps, size 7) to get training groups and test assignments; compute the 7 training-group centroids in Ztr space (Manhattan); flag the 15% of test rows with the largest second-nearest/nearest centroid-distance ratio; weight each feature by its eta-squared (between-group / total variance) from the traini
- **Soft probabilistic assignment to map nodes**: Built: a soft-probabilistic variant of vote_links (best.py). In each of 20 maps, rows were assigned to nodes with a softmax over negative Manhattan distances, tau = median of row-to-winner distances, and the co-assignment matrices S and T were built as Ptr @ Ptr.T and Pte @ Ptr.T summed over maps, replacing the hard links()-based C matrix. Tested locally on rqa and autocorr, seed 1, 3 folds: rqa 0
- **Decorrelate features by whitening rotation**: Built: whitening rotation before vote_links — compute the 27x27 covariance of Ztr, project onto its eigenvectors, scale each component by 1/sqrt(eigenvalue + 0.01*max eigenvalue), project back, apply the same linear transform to Zte, then run the unchanged vote_links (maps=20, size=7, passes=200). Score: mean 0.9369 vs best 0.8872 (+0.0498, SE 0.0075, 39 children better / 6 worse); rqa 0.9045 (+0.
- **Split groups at high-betweenness bridge nodes**: Built: a vote_links variant that, before the final cut, forms the group-level co-assignment matrix B from the averaged S matrix of the 20 short maps, detects a "bridge" when one group sends >40% of its total S-weight to a single other group, merges that pair, re-runs k-means with k=6 on the spectral embedding U, and splits the largest group with 2-means to recover 7 groups. Scores: identical to th
- **Use link-based node similarity directly**: Built: kept best.py (clip to ±2, whiten, 20 short robust 7x7 maps voting via vote_links) and replaced, inside each map iteration, the raw link matrix construction C = links(Z,W) + diag(2*bincount) with a ranked link matrix: L = links(Z,W) normalized by the popularity of its nodes, L/(sqrt(self+1)*sqrt(self_other)+1), where self = bincount of best-node counts (links() itself has a zero diagonal, so
- **Shortest-boundary label refinement of the cut**: Built the shortest-boundary cut refinement on top of vote_links: same 20 maps (size 7, passes 200) on clipped+whitened features, symmetrized/clipped similarity S, then 200 sweeps of greedy cut minimization (gain_j = sum_{k not in lab_i} S[i,k] - sum_{k not in lab_j} S[i,k], using correct group sums after fixing an initial bug that used the single entry S[i,li] and fragmented into 240 groups), with
- **Add co-fluctuation term to the vote graph**: Built the proposed change inside the current best vote_links method: 20 robust 7x7 maps, whitened and clipped features as in best.py; after the usual node-link similarity C/Q, added a same-node co-fluctuation term with weight 0.5. For training, M[ix_(rows_with_node_i, rows_with_node_i)] += 1/n_i for occupied nodes (n_i >= 2); for test rows, the analogous block against training rows with the same n
- **Leave-one-out child mean subtraction**: Built the leave-one-out child mean subtraction and proved it is a no-op on this dataset.

What I found: the features are already z-scored per child (every child's 8-segment block has mean exactly 0, to 1e-15, verified with movement_lab.load on rqa). Therefore for any segment i of child c, the leave-one-out mean is mean_{-i} = (sum - v_i)/7 = -v_i/7, and the proposed correction v_i - mean_{-i} = (8
- **Use Manhattan distance for final test placement**: I built the proposed idea: after the vote_links pipeline (20 robust maps, size 7, 200 passes, whitened+clipped features), I recompute the final test placement using Manhattan distance to the 7 training-group centres — np.abs(V[:,None]-centres[None]).sum(2).argmin(1) — instead of the Euclidean distance, to match the Manhattan geometry used when training the maps and building the link matrices.

Wha
- **Node-majority vote for ambiguous test rows**: Built the proposed node-majority vote on top of best.py: after the 20-map spectral pipeline, one extra map (train_map(Ztr, 1000*seed, 7)), a 7x len(W) group x node contingency table with Laplace +1 from the training rows, and reassignment of test rows farther than the 70th percentile of centroid distances to argmax of the node's group distribution. Two failures. (1) The fixed scorer rejected it ou
- **Crawling consistency score as extra feature**: Built: the idea as literally specified (nearest same-child row distance via re-calling load inside cluster) is impossible — the scorer runs without data files, shuffles rows so child IDs cannot be aligned to Ztr, and the rules forbid guessing child membership. I built the nearest legal proxy: a 28th column appended after whitening holding the z-score of each row's nearest-neighbour distance in Ztr
- **Rank-average Manhattan and Euclidean in map**: Built: the best method (whitened 7x7 robust maps, 20 short maps voting through a normalised link matrix, spectral embedding of the rows) with ONE change: in every map iteration the winner and the (best, second-best) pair of every row are chosen by the average of the Manhattan rank and the Euclidean rank over prototypes, instead of raw Manhattan distance; test rows are projected with the same rank-
- **Mixed grid sizes across maps**: Built the mixed-grid-size variant of the vote-links method: the 20 maps alternate between size 5 (25 nodes) and size 7 (49 nodes), each map's link matrix Q padded into a 49x49 block before accumulating into S and T (the padding is in fact a no-op, since size-5 maps only produce node indices 0..24, so the real change is just the alternating resolution). Everything else (whitening, self-count normal
- **Conductance-aware spectral cut via random walks**: Built the random-walk conductance-aware spectral cut on top of best.py: after averaging the normalized vote matrix S over 20 maps, computed P = D^{-1}S, took the per-node self-return factor r_i = 1/P[i,i], multiplied each eigenvector row U[i,:] by 1/sqrt(r_i) before k-means (and used the rescaled rows consistently in the test projection V). Tested locally: rqa seed1 0.8912 vs 0.8935 (best), autoco
- **High-pass filter on vote matrix edges**: Built: the current best vote-links method, with a high-pass filter applied to each map's 49x49 vote matrix Q before averaging: Qf = Q - 0.5*(M@Q@M), where M is the row-normalized average over each hex-grid node and its 6 lattice(7) neighbours, plus a diagonal shift so the matrix is nonnegative; then top_vectors + k-means and the test projection exactly as before.

Scores: mean 0.9346 vs best 0.939
- **Local scaling of distances in map training**: Built local density scaling on top of the best method: after clipping and whitening, each training row is divided by rho_i = mean Euclidean distance to its 5 nearest training rows (computed once, O(n^2)), and each test row by the mean distance to its 5 nearest training rows; the scaled matrices then feed the 20-map voting pipeline exactly as before. The scorer says it wins: mean 0.9450 vs 0.9392 (
- **Tissue-specific gain on each feature block**: Built: after whitening (unchanged from best.py), split the 27 columns into five consecutive blocks of sizes 5,5,5,5,7 (feature names are not available to the submitted function because the scorer runs without data files, so the fallback split was used), and multiplied each block's columns by gain = 1 / mean whitened sd of that block computed on Ztr; the rest of the 20-map voting pipeline was untou
- **Centre the embedding at the origin before k-means**: Built the centred-embedding variant of best.py: after top_vectors(S, 7), subtract the degree-weighted mean mu (weights = S's row sums, i.e. d**2 from top_vectors) from U, then proceed with unit_rows(U) and kmeans exactly as before, mapping test rows through the same centred U. Verified on rqa: it runs in ~9 s per seed, produces 7 groups, deterministic. Local comparison on rqa seeds 0-2: baseline 0
- **Increase map passes to 400 in vote loop**: I built the proposed change: in the whitened vote pipeline (best.py), each of the 20 map calls in the loop uses train_map(..., passes=400) instead of passes=200, with nothing else changed. A local check on one rqa fold looked mildly positive (0.9375 vs 0.9306), but the scorer says otherwise: mean 0.9334 vs the current best 0.9392 (-0.0058, SE 0.0017), driven by rqa dropping 0.0110 (0.8970) while a
- **Reduce to 10 maps, keep size 7**: Built: the same spectral-vote method as best.py, but with the map-vote loop reduced from 20 maps to 10 maps (grid size 7, passes 200, accumulation divided by 10). First checked on rqa/seed 1 with run_python: it runs in ~0.9 s per split and produces 7 groups. The fixed scorer then gave mean 0.9358 vs the best 0.9392 (rqa 0.9028, -0.0052; autocorr 0.9688, -0.0017). The change is not a win: it is wit
- **Inverse-frequency row resampling in maps**: Built the proposed inverse-frequency row resampling: ran the current vote-map pipeline once to obtain a coarse 7-group assignment, set per-row weights w_i = 1/count(group(i)) (normalized to sum to n), and in a second 20-map pass trained each map on a bootstrap-resampled copy of Ztr drawn with those weights (fixed np.random.default_rng seed per map), computing the link matrix and occupancy counts f
- **Hierarchical cut: thick for dense, thin for sparse**: Built the hierarchical-cut idea on top of best.py: after top_vectors(S, GROUPS), run a coarse k-means on U, find the coarse group with the highest within-group density in S, and give it a dedicated 2-means split while keeping the others intact. The literal spec (3-means coarse + one split) only yields 4 groups, so I submitted the coherent 7-group reconstruction (coarse 6-means, densest group split
- **Seed-diverse maps for structural variety**: Built: seed-diverse maps — replaced the 20 identical-geometry robust size-7 maps of best.py with 5 groups of 4 maps, varying grid size ([5,6,7,7,8]), alternating robust=False/True across groups, and Manhattan distances for the first 3 groups (test assignments computed with the same metric flag as each group's map). Each map's Q is averaged within its group, the 5 group-averages combined equally; t
- **Downweight rows with low cross-map co-assignment consistency**: I built the "downweight rows with low cross-map co-assignment consistency" idea on top of best.py. As literally specified it is degenerate: R[r,r] accumulates exactly the same quantity as S[r,r] (both add Q_i[a_i[r], a_i[r]]/20 per map), so consistency_c = R[r,r]/S[r,r] = 1 for every row and clip(.,0.5,1.5) gives weight 1 everywhere — a no-op that cannot change the output.

I therefore also tested
- **Neighborhood-consistency refinement of test assignments**: Built the neighborhood-consistency refinement exactly as specified: after the best pipeline (20 robust maps, whitened features, top_vectors + kmeans for training groups, prototype-distance assignment for test rows), I computed a Gaussian affinity matrix A_test = exp(-dist(Zte, Ztr)/median(dist(Ztr, Ztr))) on the whitened features, summed it per training group, normalized per test row, and reassign
- **Rank-normalize node profiles before the correlation**: Built: inside the 20-map vote loop of the current best method, after the sqrt(selfc) occupancy normalization of L = links(Ztr, W), each node's link-count row was replaced by average-tie ranks (ranks of the node's partners, symmetrized as (rk+rk.T)/2, plus 0.5*I) before the d-normalization and accumulation of S and T; everything else (whitening, 20 maps of 7 nodes, top_vectors, kmeans, test assignm
- **Two-phase training with replayed consolidation**: Built the two-phase procedure exactly as specified: 20 phase-1 maps (size=7, 200 passes, alpha=(0.05,0.01), robust), then for each map a phase-2 retraining with a fresh replay sequence from seed 5000+i — 60 passes at alpha=(0.03,0.01), then the same 60 passes' worth of indices replayed 5 more times (300 extra passes) at alpha=(0.005,0.002); a, b, L, selfc, C, Q recomputed on the consolidated maps 
- **Surround inhibition on the node link matrix**: Built: the current best cluster (20 robust 7-node maps, whitened features, selfc-normalized link matrix, top-7 eigenvectors + k-means of node rows, test rows assigned by distance to centres) with one change — after computing L = links(Ztr, W), a difference-of-Gaussians surround is applied using the hexagonal grid geometry (lattice(7)): W_inner = exp(-(G/1.0)^2), W_outer = exp(-(G/3.0)^2), and L is
- **Quantile-transform each feature before whitening**: I built the proposed idea: after clipping to [-2,2], each feature column is replaced by its normal quantile (mid-rank empirical CDF mapped through Acklam's inverse-normal-CDF approximation, test values mapped via np.searchsorted against the training sorted array, clipped to [-2.5,2.5]) before the existing whiten() and the 20-map voting pipeline, unchanged otherwise.

Outcome: the idea is clearly w
- **Multi-projection spectral ensemble with consensus**: Built the multi-projection spectral ensemble: after whiten(), 5 random 20-dim orthogonal projections (QR of seeded Gaussians), the full best.py pipeline (20 robust maps → normalized links → spectral S/T embedding → k-means → test assignment) run on each projected space, then consensus by majority vote with the 5 labelings aligned via max-overlap permutation.

Result: clearly worse. On rqa the cons
- **Nine groups then merge by mutual reachability**: Built the proposed change: in the final step, kmeans with k=9 on unit_rows(U), then iterative merging of the pair of groups with the lowest density ratio (mean within-pair distance over mean between-group distance) until 7 groups remain, with merged-group centres = mean of the sub-groups' unit rows for test placement. Everything else kept identical to best.py (whitening, 20 robust maps, link norma
- **Landmark-based assignment via frequent waypoints**: Built: best.py's pipeline (clip ±2, whiten, 20 short 7x7 robust maps, degree-normalized link voting, spectral embedding) run on the whitened features augmented with 7 extra one-hot columns encoding the nearest of 7 kmeans "landmarks". Local check on rqa seed 1 gave 0.831 vs best 0.894; the scorer confirmed the drop on the two scored sets: mean 0.8955 vs 0.9392 best (−0.044, se 0.005; rqa −0.067, a
- **Degree-balanced spectral embedding via normalization**: Built the degree-corrected spectral embedding: after top_vectors(S, 7), each row of U was divided by sqrt(degree) (= the third output d of top_vectors, since d = sqrt(rowsum)), re-normalized to unit length, and k-means plus the test projection were run in that corrected space. Everything else (whitening, 20 voting maps, Q normalization) kept from the current best.

Scores: local run on 10 rqa fold
- **Sharpen test placement by removing strong self-links**: Built: the current best method (whitened, 20-map affinity S/T, top-vectors + k-medoid placement) with one change — before the final placement, each test row's affinity vector T[r,:] is shifted down by 0.3 * its own maximum (row-max subtraction, negatives clamped to 0), then row-normalized as before. Runs fine (~9 s per set/seed, 7 groups, per-row so test rows stay independent).

Scores: official s
- **Decouple map exploration with per-map row shuffling and jitter**: Built the proposed change: inside the 20-map loop, each map's training data was perturbed before train_map — Gaussian jitter with sd 0.15 on every column plus a fresh row permutation, both from a per-map rng — with test rows accumulated against the un-jittered Zte and the vote accumulation (link matrix, occupancy normalisation, top-vectors, k-means) untouched. It ran correctly (7 groups, ~1.7 s pe
