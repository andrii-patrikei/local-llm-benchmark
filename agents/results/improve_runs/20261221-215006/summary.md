# Improvement run 20261221-215006

546 ideas in 482.8 minutes, 3 agents, ideas by nemochonk, coder, dice. Start 0.8944, best now 0.9009 (search seeds; this number is optimistic, --final is the honest one).

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 389 | 332 | 70 | 1 | +0.0072 |
| dice (random settings) | 157 | 157 | 9 | 0 | +0.0070 |

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 168 | Child-level bootstrap of training rows | coder | 1 | crashed | not run |  | no |
| 169 | Weighted voting favouring consistent maps | coder | 1 | +0.0000 | not run |  | no |
| 170 | Manhattan→cosine distance for reading | coder | 1 | -0.0359 | not run |  | no |
| 188 | Grid size 8×8 with 15 maps (fewer, longer) | coder | 1 | +0.0021 | +0.0008 (0.0015) | 22 / 20 | no |
| 191 | Asymmetric clipping: cap only upper tail | coder | 2 | +0.0009 | +0.0030 (0.0016) | 22 / 18 | no |
| 193 | vote_links with maps=30, size=8, passes=400, features limited to 4 sd | dice | 1 | +0.0062 | +0.0045 (0.0019) | 28 / 15 | no |
| 194 | Average 7×7 and 8×8 grid votes | coder | 2 | -0.0002 | not run |  | no |
| 195 | Trim training rows: drop 10% most extreme children | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 200 | Soft assignment via k-nearest neighbors in co-association | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 204 | Robust scaling before map voting | nemochonk | 1 | -0.0005 | not run |  | no |
| 207 | vote_links with maps=10, size=8, passes=400, features limited to 2 sd | dice | 1 | +0.0060 | +0.0057 (0.0019) | 29 / 12 | no |
| 208 | Distance-confidence-weighted map links | nemochonk | 1 | -0.0025 | not run |  | no |
| 209 | Slower maps with lower final pull | nemochonk | 1 | -0.0046 | not run |  | no |
| 210 | Second-node rescue for test segments | nemochonk | 1 | +0.0012 | +0.0011 (0.0009) | 12 / 10 | no |
| 213 | Per-child majority voting over 8-segment blocks | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 216 | Drop crawling duplicates from training | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 227 | Iterative refinement: re-cluster with pseudo-labels | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 229 | vote_links with maps=30, size=8, passes=400, features as they are | dice | 1 | +0.0021 | +0.0044 (0.0016) | 29 / 13 | no |
| 230 | Wider clipping range for vote_links | coder | 1 | +0.0049 | +0.0012 (0.0018) | 25 / 18 | no |
| 231 | Downweight redundant feature columns | nemochonk | 1 | -0.2880 | not run |  | no |
| 232 | Joint spectral reading of map votes | nemochonk | 1 | +0.0023 | -0.0028 (0.0017) | 16 / 27 | no |
| 233 | Euclidean winners inside robust maps | nemochonk | 1 | -0.0051 | not run |  | no |
| 234 | Child-consensus test placement | nemochonk | 1 | -0.0326 | not run |  | no |
| 241 | Two-sided feature winsorization | coder | 1 | -0.0002 | not run |  | no |
| 243 | Feature-set stratified co-association voting | coder | 1 | -0.0817 | not run |  | no |
| 246 | Nearest training prototypes for test rows | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 255 | Drop crawling duplicate segments | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 258 | Blend map and map-free co-association | nemochonk | 2 | -0.0137 | not run |  | no |
| 261 | vote_links with maps=20, size=8, passes=400, features limited to 3 sd | dice | 1 | +0.0032 | -0.0008 (0.0015) | 20 / 22 | no |
| 262 | Double independent map ensemble | nemochonk | 1 | +0.0009 | +0.0006 (0.0010) | 18 / 19 | no |
| 263 | Row-normalize link evidence | nemochonk | 1 | +0.0005 | -0.0001 (0.0016) | 23 / 20 | no |
| 264 | Clip after robust winsorization | nemochonk | 1 | -0.0002 | not run |  | no |
| 278 | Widen ensemble to 50 maps, same seed | coder | 1 | -0.0005 | not run |  | no |
| 279 | Mixture of grid sizes: 7×7 and 8×8 maps together | coder | 1 | -0.0028 | not run |  | no |
| 280 | vote_links with maps=10, size=8, passes=200, features limited to 2 sd | dice | 1 | +0.0016 | +0.0012 (0.0023) | 25 / 23 | no |
| 281 | Sharpen links by raising to power before voting | coder | 1 | -0.0019 | not run |  | no |
| 282 | Add Gaussian noise to prototypes during map training | coder | 1 | -0.0009 | not run |  | no |
| 284 | vote_links with maps=10, size=8, passes=200, features limited to 3 sd | dice | 1 | +0.0007 | -0.0013 (0.0014) | 18 / 23 | no |
| 285 | Restandardize features after clipping | nemochonk | 1 | -0.0005 | not run |  | no |
| 290 | Median prototypes for map training | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 291 | Link-based local group repair | nemochonk | 1 | +0.0000 | not run |  | no |
| 295 | vote_links with maps=30, size=8, passes=400, features limited to 2 sd | dice | 1 | +0.0039 | +0.0032 (0.0018) | 29 / 18 | no |
| 296 | Distance-weighted training-row neighbours | nemochonk | 1 | +0.0016 | +0.0011 (0.0016) | 16 / 17 | no |
| 297 | Child-aware link matrix for test placement | coder | 1 | +0.0014 | +0.0019 (0.0016) | 19 / 14 | no |
| 298 | Spectral reading with adaptive k | coder | 1 | +0.0000 | not run |  | no |
| 301 | Mutual kNN graph for test assignment | coder | 2 | -0.0088 | not run |  | no |
| 309 | vote_links with maps=20, size=8, passes=400, features limited to 4 sd | dice | 1 | +0.0049 | +0.0041 (0.0015) | 25 / 17 | no |
| 310 | Train maps on child-averaged prototypes | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 311 | Capacity-constrained spectral reading | nemochonk | 1 | -0.0345 | not run |  | no |
| 312 | Transductive neighbour co-association placement | nemochonk | 2 | +0.0016 | -0.0003 (0.0010) | 19 / 15 | no |
| 313 | Reliability-weighted feature distances | nemochonk | 1 | -0.0046 | not run |  | no |
| 319 | Crawling duplicate consensus within groups | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 323 | vote_links with maps=20, size=8, passes=400, features limited to 2 sd | dice | 1 | +0.0070 | +0.0033 (0.0019) | 23 / 20 | no |
| 324 | Subsample rows per map for diversity | coder | 1 | -0.0028 | not run |  | no |
| 325 | Rank-based distance for map training | coder | 2 | -0.0025 | not run |  | no |
| 326 | Wider neighbourhood kNN for test placement | coder | 1 | +0.0002 | +0.0009 (0.0017) | 17 / 17 | no |
| 333 | Feature-set specific clipping bounds | coder | 1 | +0.0016 | -0.0026 (0.0014) | 16 / 31 | no |
| 337 | Project onto leading principal components | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 349 | Exploit each child's seven tasks | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 350 | Read links with PAM medoids | nemochonk | 1 | -0.1167 | not run |  | no |
| 352 | Balance map influence by children | nemochonk | 1 | -0.0056 | not run |  | no |
| 363 | Gaussian smoothing before distance computation | coder | 1 | -0.0023 | not run |  | no |
| 364 | Mutual information feature weighting | coder | 1 | -0.0030 | not run |  | no |
| 371 | Rank-preserved distance with tie averaging | coder | 1 | -0.0141 | not run |  | no |
| 374 | Iterative prototype refinement on clipped data | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 377 | Sparse similarity graph reading | nemochonk | 1 | -0.0282 | not run |  | no |
| 380 | Feature-wise split-half stability weights | nemochonk | 1 | -0.0014 | not run |  | no |
| 381 | Average-linkage reading of map links | nemochonk | 2 | -0.0155 | not run |  | no |
| 382 | Per-map robust distance normalisation | nemochonk | 1 | -0.0039 | not run |  | no |
| 383 | Rank-transform test placement via kNN | coder | 1 | +0.0005 | +0.0005 (0.0015) | 18 / 18 | no |
| 384 | Drop the diagonal from co-association | coder | 1 | -0.0032 | not run |  | no |
| 385 | Weight features by silhouette-based stability | coder | 1 | -0.0046 | not run |  | no |
| 386 | Two-step ensemble: coarse then fine maps | coder | 1 | -0.0035 | not run |  | no |
| 387 | Normalize spectral embedding rows | nemochonk | 1 | -0.0005 | not run |  | no |
| 388 | Use robust correlation map distances | nemochonk | 1 | -0.0176 | not run |  | no |
| 389 | Read groups with kernel kmeans | nemochonk | 1 | +0.0019 | +0.0015 (0.0012) | 14 / 12 | no |
| 390 | Average task-feature distance profiles | nemochonk | 1 | +0.0000 | not run |  | no |
| 391 | Distance-weighted averaging of co-association | coder | 2 | +0.0005 | -0.0004 (0.0005) | 5 / 9 | no |
| 392 | Iterated conditional mode on co-association | coder | 1 | +0.0007 | -0.0009 (0.0011) | 18 / 17 | no |
| 393 | Wider map grid with fewer maps | coder | 1 | -0.0044 | not run |  | no |
| 394 | Soft symmetric normalization of co-association | coder | 1 | -0.0016 | not run |  | no |
| 395 | Longer prototype training schedule | nemochonk | 1 | +0.0046 | +0.0022 (0.0015) | 22 / 20 | no |
| 396 | Multi-start spectral k-means | nemochonk | 1 | -0.0002 | not run |  | no |
| 397 | Median spectral centroids for placement | nemochonk | 1 | -0.0011 | not run |  | no |
| 398 | Blend map and direct spectral evidence | nemochonk | 1 | +0.0000 | not run |  | no |
| 399 | Tighten co-association before spectral reading | coder | 1 | -0.0039 | not run |  | no |
| 400 | Add Euclidean distance maps to ensemble | coder | 1 | -0.0035 | not run |  | no |
| 401 | Cosine-similarity co-association instead of binary links | coder | 1 | -0.1134 | not run |  | no |
| 402 | Weight maps by training reconstruction quality | coder | 1 | -0.0023 | not run |  | no |
| 403 | Recursive spectral bipartitions | nemochonk | 1 | -0.0539 | not run |  | no |
| 404 | Consensus across learning rates | nemochonk | 1 | -0.0137 | not run |  | no |
| 405 | Feature ablation consensus weights | nemochonk | 1 | -0.0037 | not run |  | no |
| 406 | Truncated prototype distance voting | nemochonk | 1 | -0.0019 | not run |  | no |
| 407 | MAD-based adaptive clipping before ensemble | coder | 1 | -0.0127 | not run |  | no |
| 408 | Weighted nearest-neighbour test placement | coder | 1 | +0.0012 | +0.0024 (0.0016) | 21 / 15 | no |
| 409 | Ensemble co-association thresholded at median | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 410 | Group-balanced spectral k-means init | coder | 1 | -0.0273 | not run |  | no |
| 411 | Robust scale before clipping | nemochonk | 1 | -0.0005 | not run |  | no |
| 412 | Blend dense and coarse map grids | nemochonk | 1 | -0.0028 | not run |  | no |
| 413 | Map-link similarity test placement | nemochonk | 1 | +0.0007 | +0.0007 (0.0011) | 11 / 15 | no |
| 414 | Two-step similarity propagation | nemochonk | 1 | -0.0007 | not run |  | no |
| 415 | Winsorize instead of clip | coder | 1 | +0.0016 | -0.0017 (0.0021) | 21 / 26 | no |
| 416 | Feature subset ensemble voting | coder | 1 | -0.0058 | not run |  | no |
| 417 | Larger ensemble with early stopping | coder | 1 | -0.0005 | not run |  | no |
| 418 | Co-association rank normalization | coder | 1 | -0.0188 | not run |  | no |
| 419 | Bootstrap training for each ensemble map | nemochonk | 1 | -0.0016 | not run |  | no |
| 420 | Whiten correlated feature directions | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 421 | Downweight isolated rows in co-association | nemochonk | 1 | -0.0028 | not run |  | no |
| 422 | Child-independent map subsampling consensus | nemochonk | 1 | -0.0014 | not run |  | no |
| 423 | Asymmetric nearest-neighbor test placement | coder | 1 | +0.0025 | -0.0005 (0.0013) | 18 / 21 | no |
| 424 | Two-scale map ensemble at size 6 and 9 | coder | 1 | -0.0046 | not run |  | no |
| 425 | Mutual-kNN sharpening of test placement | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 426 | Gaussian kernel on co-association distances | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 427 | Child-balanced test assignment | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 428 | Suppress within-child map links | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 429 | Empirical-quantile feature transform | nemochonk | 1 | +0.0060 | +0.0043 (0.0025) | 31 / 15 | no |
| 430 | Cross-child prototype training | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 431 | Rank-weighted nearest-neighbour test placement | coder | 1 | -0.0030 | not run |  | no |
| 432 | Larger neighbourhood with majority-only voting | coder | 1 | -0.0046 | not run |  | no |
| 433 | Group-size-adjusted nearest-neighbour placement | coder | 1 | +0.0007 | +0.0018 (0.0018) | 27 / 14 | no |
| 434 | Feature-set-specific neighbourhood size | coder | 1 | +0.0021 | +0.0007 (0.0014) | 15 / 16 | no |
| 435 | Transductive joint link graph | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 436 | Consensus node-level spectral reading | nemochonk | 1 | -0.0190 | not run |  | no |
| 437 | Within-child affinity smoothing | nemochonk | 0 | dropped by the agent after its own tests | not run |  | no |
| 438 | Reliability-weighted feature distances | nemochonk | 1 | -0.0074 | not run |  | no |
| 439 | Quantile transform with 1-NN test placement | coder | 1 | +0.0007 | -0.0032 (0.0035) | 21 / 27 | no |
| 440 | Train maps on quantile-transformed features only | coder | 2 | +0.0072 | +0.0043 (0.0026) | 31 / 17 | no |
| 441 | Exclude crawling segments before map training | coder | 1 | -0.0074 | not run |  | no |
| 442 | Distance-weighted spectral embedding input | coder | 1 | -0.0002 | not run |  | no |
| 443 | Project onto dominant motion directions | nemochonk | 1 | -0.0046 | not run |  | no |
| 444 | Train maps for longer | nemochonk | 2 | +0.0046 | +0.0032 (0.0018) | 32 / 20 | no |
| 445 | Read consensus with medoid clusters | nemochonk | 1 | -0.0875 | not run |  | no |
| 446 | Bound each feature contribution to distance | nemochonk | 1 | -0.0058 | not run |  | no |
| 447 | Child-block-aware ensemble training | coder | 1 | -0.0005 | not run |  | no |
| 448 | Task-count-aware group merging in spectral reading | coder | 1 | +0.0002 | -0.0012 (0.0006) | 6 / 20 | no |
| 449 | Ensemble variance-based test row confidence | coder | 1 | -0.0030 | not run |  | no |
| 450 | Second-order neighborhood in spectral embedding | coder | 1 | -0.0005 | not run |  | no |
| 451 | Rank-transformed features inside map training only | coder | 1 | -0.0097 | not run |  | no |
| 452 | Pass schedule: ramp passes per map in ensemble | coder | 1 | +0.0021 | -0.0014 (0.0013) | 23 / 23 | no |
| 453 | Symmetric normalization before spectral reading | coder | 1 | -0.0023 | not run |  | no |
| 454 | Weight features by between-task discriminability | coder | 1 | -0.0153 | not run |  | no |
| 455 | Child-level consensus training | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 456 | Rank-ramp ensemble passes | coder | 1 | -0.0014 | not run |  | no |
| 457 | Top-k sparsified spectral graph | coder | 1 | -0.0032 | not run |  | no |
| 458 | Task-size-aware group merging | coder | 1 | -0.0039 | not run |  | no |
| 459 | MAD-based robust feature clipping | coder | 1 | -0.0127 | not run |  | no |
| 460 | Ensemble co-association with Jaccard normalization | coder | 1 | -0.0157 | not run |  | no |
| 461 | Cosine distance for test placement | coder | 1 | -0.0095 | not run |  | no |
| 462 | Adaptive ensemble size by feature-set stability | coder | 1 | -0.0002 | not run |  | no |
| 463 | Widen links to second-best-2 neighborhood | coder | 1 | -0.0016 | not run |  | no |
| 464 | Random subspace projection per map | coder | 1 | -0.0127 | not run |  | no |
| 465 | Co-association row-degree normalization | coder | 1 | +0.0023 | +0.0010 (0.0009) | 18 / 12 | no |
| 466 | Larger map grid with fewer maps | coder | 1 | -0.0044 | not run |  | no |
| 467 | Drop diagonal from co-association | coder | 1 | -0.0032 | not run |  | no |
| 468 | Power-transform co-association to sharpen | coder | 1 | -0.0014 | not run |  | no |
| 469 | Rank-normalize each map's co-association | coder | 1 | -0.0201 | not run |  | no |
| 470 | Larger ensemble with fewer passes | coder | 1 | -0.0065 | not run |  | no |
| 471 | Larger ensemble with fewer maps | coder | 1 | -0.0035 | not run |  | no |
| 472 | Asymmetric co-association: boost within-group links | coder | 1 | +0.0002 | -0.0018 (0.0010) | 14 / 26 | no |
| 473 | Iterative re-training with group-refined features | coder | 1 | -0.0049 | not run |  | no |
| 474 | Multi-scale grid ensemble: mix 7x7 and 8x8 maps | coder | 1 | -0.0028 | not run |  | no |
| 475 | Asymmetric clip: 2 sigma down, 5 up | coder | 1 | +0.0039 | +0.0017 (0.0015) | 24 / 19 | no |
| 476 | Test placement by group centroid cosine | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 477 | Ensemble of two clip levels: ±2 and ±5 | coder | 1 | +0.0025 | +0.0003 (0.0014) | 19 / 19 | no |
| 478 | Mutual-kNN group reinforcement before reading | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 479 | Spectral reading on median-neighbor graph | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 480 | Distance-weighted ensemble test placement | coder | 1 | +0.0005 | +0.0003 (0.0012) | 16 / 20 | no |
| 481 | Ensemble with varying alpha decay schedules | coder | 1 | -0.0039 | not run |  | no |
| 482 | Two-stage ensemble: coarse then fine maps | coder | 1 | -0.0056 | not run |  | no |
| 483 | Asymmetric clip at -2/+5 with 40 maps | coder | 1 | +0.0019 | -0.0007 (0.0014) | 17 / 21 | no |
| 484 | Degree-normalize C then boost top-k | coder | 1 | -0.0083 | not run |  | no |
| 485 | Weighted majority test placement via C | coder | 1 | +0.0007 | +0.0000 (0.0009) | 17 / 18 | no |
| 486 | Alpha=0.03 fixed for all maps | coder | 1 | +0.0012 | +0.0015 (0.0015) | 28 / 18 | no |
| 487 | Co-association on rank-transformed features | coder | 2 | -0.0025 | not run |  | no |
| 488 | Trimmed-mean ensemble co-association | coder | 1 | -0.0002 | not run |  | no |
| 489 | Consensus pre-clustering before spectral reading | coder | 1 | -0.0049 | not run |  | no |
| 490 | Gaussian kernel smoothing on co-association | coder | 1 | -0.0062 | not run |  | no |
| 491 | Soft power-law weighting of co-association | coder | 1 | -0.0060 | not run |  | no |
| 492 | Nearest-centroid test assignment via spectral embedding | coder | 1 | +0.0028 | +0.0005 (0.0012) | 16 / 16 | no |
| 493 | Consensus co-association from multiple clip levels | coder | 1 | -0.0005 | not run |  | no |
| 494 | Mutual-kNN graph refinement before spectral reading | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 495 | Two-pass clip using group medians | coder | 1 | crashed | not run |  | no |
| 496 | Larger ensemble at 60 maps, 50 passes | coder | 1 | -0.0083 | not run |  | no |
| 497 | Rank-average test placement from C matrix | coder | 1 | -0.0134 | not run |  | no |
| 498 | Group-balanced spectral eigenvector scaling | coder | 1 | -0.0329 | not run |  | no |
| 499 | Widen test placement to top-40 neighbors | coder | 1 | +0.0002 | +0.0019 (0.0013) | 16 / 12 | no |
| 500 | Spectral eigenvector scaling by inter-group gap | coder | 1 | -0.0056 | not run |  | no |
| 501 | Self-tuning sparsification of co-association | coder | 1 | +0.0002 | +0.0009 (0.0010) | 18 / 16 | no |
| 502 | Iterative clip tightening from group spreads | coder | 1 | -0.0727 | not run |  | no |
| 503 | Per-child map training, child-level voting | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 504 | Quantile-normalize features across children | coder | 2 | +0.0065 | +0.0095 (0.0027) | 36 / 11 | **yes** |
| 505 | Laplacian eigenmap with adaptive k for reading | coder | 1 | -0.1194 | not run |  | no |
| 506 | Consensus co-association from child-bootstrap maps | coder | 1 | -0.0023 | not run |  | no |
| 507 | Winsorize instead of clip at ±2.5 | coder | 1 | -0.0002 | not run |  | no |
| 508 | Feature subset ensemble across maps | coder | 1 | -0.0104 | not run |  | no |
| 509 | Two-round reading: re-vote after first pass | coder | 1 | +0.0000 | not run |  | no |
| 510 | Pass 200 for all 30 maps | coder | 1 | +0.0002 | +0.0026 (0.0012) | 24 / 10 | no |
| 511 | Exclude crawling segments during map training | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 512 | Bootstrap 80% of rows per map | coder | 1 | -0.0019 | not run |  | no |
| 513 | Increase ensemble to 35 maps at 85 passes | coder | 1 | -0.0016 | not run |  | no |
| 514 | Add inter-quantile-range spread as feature weight | coder | 1 | -0.0028 | not run |  | no |
| 515 | Per-map spectral reading, majority-vote labels | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 516 | Weight maps by silhouette before averaging C | coder | 1 | +0.0000 | not run |  | no |
| 517 | Cosine-similarity distance for test placement | coder | 1 | +0.0000 | not run |  | no |
| 518 | Larger ensemble with 50 maps at 60 passes | coder | 1 | -0.0012 | not run |  | no |
| 519 | Child-weighted co-association averaging | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 520 | Manhattan distance with per-feature absolute scaling | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 521 | Use top-9 eigenvectors instead of top-7 | coder | 1 | -0.0252 | not run |  | no |
| 522 | Group-size-aware majority for test placement | coder | 1 | -0.0012 | not run |  | no |
| 523 | Per-child rank normalization before clipping | coder | 1 | -0.6363 | not run |  | no |
| 524 | Co-association power spectrum reweighting | coder | 1 | -0.0035 | not run |  | no |
| 525 | Manhattan distance on quantile-transformed features | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 526 | Larger map grid with fewer maps | coder | 1 | -0.0016 | not run |  | no |
| 527 | Co-association with group-balanced row scaling | coder | 1 | -0.0009 | not run |  | no |
| 528 | Train maps on random row subsets at 90% | coder | 1 | -0.0002 | not run |  | no |
| 529 | Post-hoc label smoothing via neighbor consensus | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 530 | Asymmetric alpha schedule favoring early moves | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 531 | Symmetric-normalize C before spectral reading | coder | 1 | -0.0035 | not run |  | no |
| 532 | Use child-level mean for test placement | coder | 1 | +0.0007 | +0.0008 (0.0008) | 16 / 10 | no |
| 533 | Reduce ensemble to 20 maps at 150 passes | coder | 1 | -0.0002 | not run |  | no |
| 534 | Sharpen co-association with top-k sparsification before reading | coder | 1 | -0.0009 | not run |  | no |
| 535 | Power-transform features before quantile normalization | coder | 1 | +0.0000 | not run |  | no |
| 536 | Reciprocal co-association for reading | coder | 1 | -0.0171 | not run |  | no |
| 537 | Exclude worst-performing feature set maps | coder | 1 | -0.0056 | not run |  | no |
| 538 | Laplacian-smoothed test placement from C matrix | coder | 1 | +0.0007 | +0.0016 (0.0005) | 16 / 3 | no |
| 539 | Rank features by cluster separation weight | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 540 | Mutual kNN sparsification of co-association | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 541 | Multi-scale ensemble: mix 7×7 and 9×9 grids | coder | 1 | +0.0002 | -0.0003 (0.0011) | 18 / 16 | no |
| 542 | Iterative label propagation for test placement | coder | 1 | +0.0002 | +0.0004 (0.0008) | 13 / 13 | no |
| 543 | Pairwise absolute-difference distance for voting | coder | 1 | -0.0748 | not run |  | no |
| 544 | Sharpen C with rank-based binarization | coder | 2 | -0.0019 | not run |  | no |
| 545 | Larger grid size 9x9 with 30 maps | coder | 1 | -0.0023 | not run |  | no |
| 546 | Weighted map voting by link density | coder | 1 | +0.0000 | not run |  | no |
| 547 | Gaussian softening of co-association | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 548 | Per-child rank normalization within groups | coder | 1 | -0.0058 | not run |  | no |
| 549 | Trimmed-mean prototype initialization for maps | coder | 1 | +0.0000 | not run |  | no |
| 550 | Co-association row-threshold before spectral reading | coder | 1 | +0.0000 | not run |  | no |
| 551 | Rank-distance map training on quantile features | coder | 1 | -0.0104 | not run |  | no |
| 552 | Larger clip threshold at ±3.0 | coder | 1 | -0.0012 | not run |  | no |
| 553 | Majority-vote test assignment from 3 nearest map groups | coder | 1 | -0.0060 | not run |  | no |
| 554 | Feature subset diversity across maps | coder | 1 | -0.0053 | not run |  | no |
| 555 | Tighter quantile clip at ±2.0 | coder | 1 | -0.0016 | not run |  | no |
| 556 | Sqrt-scale co-association before spectral | coder | 1 | -0.0107 | not run |  | no |
| 557 | Add 5 nearest-neighbor maps to ensemble | coder | 1 | -0.0102 | not run |  | no |
| 558 | Larger alpha schedule for map training | coder | 1 | +0.0000 | not run |  | no |
| 559 | Rank-transform co-association entries before reading | coder | 1 | -0.0204 | not run |  | no |
| 560 | Two-stage spectral: k=7 then k-means on k=10 | coder | 1 | -0.0683 | not run |  | no |
| 561 | Winsorize features at 5th/95th percentile before quantile norm | coder | 2 | -0.0026 | not run |  | no |
| 562 | Average co-association over 8x8 and 6x6 grids | coder | 1 | -0.0002 | not run |  | no |
| 563 | Rank-normalize each feature set before combining | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 564 | Consensus-weighted majority for test assignment | coder | 1 | +0.0023 | +0.0012 (0.0008) | 17 / 8 | no |
| 565 | Add random rotation before map training | coder | 1 | -0.0058 | not run |  | no |
| 566 | Binarize co-association to top-70% per row | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 567 | Tighter spectral embedding dimension | coder | 1 | -0.0648 | not run |  | no |
| 568 | Mahalanobis distance using group covariance | coder | 1 | -0.0035 | not run |  | no |
| 569 | Weighted ensemble favoring stable maps | coder | 1 | -0.0028 | not run |  | no |
| 570 | Rank-weighted co-association with soft decay | coder | 1 | -0.0083 | not run |  | no |
| 571 | Tighter link threshold in voting | coder | 1 | -0.0007 | not run |  | no |
| 572 | Gaussian kernel bandwidth from child structure | coder | 1 | -0.0375 | not run |  | no |
| 573 | Cosine similarity instead of Manhattan in maps | coder | 1 | -0.0241 | not run |  | no |
| 574 | Self-tuning ensemble size via stability | coder | 1 | -0.0012 | not run |  | no |
| 575 | Child-aware link boosting in co-association | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 576 | Feature-wise Gaussian rank transform before qnorm | coder | 1 | +0.0000 | not run |  | no |
| 577 | Two-step test placement: spectral then k-NN correction | coder | 1 | -0.0046 | not run |  | no |
| 578 | Increase map passes to 200 for better convergence | coder | 1 | +0.0007 | +0.0016 (0.0010) | 19 / 14 | no |
| 579 | Power-transform co-association before spectral | coder | 1 | -0.0058 | not run |  | no |
| 580 | Two-thirds training for map diversity | coder | 1 | -0.0035 | not run |  | no |
| 581 | Add Gaussian noise to prototypes per map | coder | 1 | -0.0007 | not run |  | no |
| 582 | Use k=8 eigenvectors in spectral reading | coder | 1 | -0.0100 | not run |  | no |
| 583 | Per-child averaging before map training | coder | 1 | -0.4384 | not run |  | no |
| 584 | Iterative co-association refinement with label-free pseudo-relabeling | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 585 | Asymmetric co-association: boost cross-child links | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 586 | Drop diagonal self-similarity from co-association | coder | 1 | +0.0005 | +0.0003 (0.0003) | 2 / 1 | no |
| 587 | Drop diagonal from co-association matrix | coder | 1 | +0.0005 | +0.0003 (0.0002) | 3 / 1 | no |
| 588 | Spectral embedding via normalized Laplacian | coder | 1 | -0.0125 | not run |  | no |
| 589 | Two-hop neighborhood smoothing of C | coder | 1 | +0.0005 | +0.0008 (0.0003) | 10 / 2 | no |
| 590 | Increase ensemble to 50 maps with fewer passes | coder | 1 | -0.0012 | not run |  | no |
| 591 | Inverse-variance weight per feature | coder | 1 | +0.0000 | not run |  | no |
| 592 | Larger ensemble with fewer passes each | coder | 1 | -0.0009 | not run |  | no |
| 593 | Symmetrize co-association before spectral | coder | 1 | +0.0000 | not run |  | no |
| 594 | Alpha decay with map-dependent jitter | coder | 1 | -0.0007 | not run |  | no |
| 595 | Subsample rows per map for diversity | coder | 1 | +0.0005 | -0.0022 (0.0013) | 13 / 21 | no |
| 596 | Symmetrize C before spectral reading | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 597 | Increase quantile clip to 3.0 | coder | 1 | -0.0012 | not run |  | no |
| 598 | Average co-association over 7x7 and 9x9 grids | coder | 1 | +0.0002 | +0.0032 (0.0014) | 26 / 15 | no |
| 599 | Subsample 85% of columns per map | coder | 1 | -0.0016 | not run |  | no |
| 600 | Mutual k-NN consistency filtering | coder | 1 | -0.0005 | not run |  | no |
| 601 | Per-child centroid placement for test rows | coder | 0 | dropped by the agent after its own tests | not run |  | no |
| 602 | Row-normalize then symmetrize C before spectral | coder | 1 | -0.0032 | not run |  | no |
| 603 | Grid spacing matched to data diameter | coder | 1 | -0.0019 | not run |  | no |
| 604 | Shar
... [155837 characters cut by export_runs.py] ...
nstead of averaging the 30 map-wise co-association matrices element-wise, it stores all 30 matrices and takes the element-wise median, then does the standard spectral reading (degree normalization, top_vectors, kmeans_7) with the quantile-normalized inputs (clip 2.5, 30 maps of size 8, 100 passes) as in the current best. It runs in ~27 s and yields 7 group
- **Weighted ensemble: drop worst 5 maps**: Built the weighted ensemble: trained 30 robust maps (size=8, passes=100) after qnorm, computed each map's co-association matrix, ranked maps by occupied nodes (non-zero row sums in the links matrix), dropped the 5 with fewest occupied nodes, and averaged the remaining 25 before spectral reading. Scored mean 0.9000 vs the current best 0.9009 (difference -0.0009, standard error 0.0010; 6 children wo
- **Sparse co-association via k-NN graph intersection**: Built the proposed sparse co-association method: kept the current best pipeline (quantile-normalize features at 2.5 sd, 30 robust 8x8 SOM maps averaged into a co-association matrix S with vote_links-style test projection), but after averaging kept only the top-10 entries per row, symmetrized S = 0.5*(S+S^T), and read groups spectrally (top_vectors + unit_rows + kmeans_7) on S.

Scores: mean 0.8449
- **Manhattan k-NN graph spectral clustering**: Built the proposed method: quantile-normalize features (clip 2.5, same as best), full 432x432 Manhattan distance, symmetric 5-NN adjacency, degree normalization Q = A/outer(s,s), top_vectors(Q,7) -> unit_rows -> kmeans for training labels, and test rows assigned by majority group among their 5 nearest training neighbours. It runs fast (~0.8 s) with 7 groups. The fixed scorer says mean accuracy 0.8
- **Subsample ensemble with 70% of training rows**: Built the subsample ensemble: the quantile-normalized inputs (clip 2.5) were kept, but each of the 30 robust 8x8 maps (100 passes) was trained on a seeded random 70% subsample (304 of 432 rows). Every row (train and test) was assigned its best and second-best node in each map; the full 432x432 co-association matrix S accumulated votes for rows sharing the same unordered (best, second-best) node pa
- **Group-size balanced spectral reading via constrained k-means**: Built the idea as specified: replicate the vote_links pipeline (30 short 8x8 robust maps -> spectral embedding -> k-means), then reassign the top-20% most ambiguous training rows (largest squared distance to their own cluster centre in the unit-normalised spectral embedding) to the smallest-size cluster, gated by "distance to that cluster's centre <= 1.5 x its median within-cluster distance".

Tes
- **Two-resolution ensemble: mix 4x4 and 8x8 maps**: Built the two-resolution ensemble: 15 robust SOMs at size 4 (16 nodes) plus 15 at size 8 (64 nodes), each map's link-based co-association matrix normalized by row sums and averaged into S (and T for test rows), then spectral embedding + k-means as in vote_links, all on qnorm-clipped features (clip 2.5, 100 passes).

Score: mean 0.8808 vs the current best 0.9009 (-0.0201, standard error 0.0027; wor
- **Feature-subset diversity across ensemble members**: Built the feature-subset-diversity ensemble: 30 robust SOM maps (8x8, 100 passes) each trained on a random 18-of-27 feature subspace (seeded per map), with per-subspace co-association matrices normalized, averaged, and read by the standard spectral clustering, keeping the qnorm(2.5) preprocessing of the current best. Scorer result: mean 0.8926 vs 0.9009 best (-0.0083, SE 0.0024; 29/37 children wor
- **Trimmed-mean co-association across ensemble**: Built the trimmed-mean co-association ensemble: 30 robust maps (size 8, 100 passes) on qnorm-clipped features, each map's row-row co-association C (links + 2x node-count diagonal boost, restricted to occupied-node rows) stacked into a 30-matrix array; for every entry the 30 values are sorted, the lowest 5 and highest 5 discarded, and the mean of the remaining 20 taken (same trimming applied to the
- **Rank-aggregate node co-occurrence before averaging**: Built a variant of the current best (quantile-normalized features + vote_links over 30 robust 8x8 maps) in which, instead of averaging raw co-association counts, each map's co-association matrix was first converted to row-wise ranks (1 = most frequent co-occurrence) and the rank matrices were averaged, then normalized by row sums and spectrally read. The fixed scorer gave mean accuracy 0.8831 vers
- **Tighten quantile clip to 3.0**: Built: identical to best.py (vote_links, 30 maps, size 8, 100 passes) but with the quantile-normalization clip raised from 2.5 to 3.0. Scores (all five sets, same seeds): mean 0.8998 vs best 0.9009, difference -0.0012 ± 0.0012 — well below the 0.005 noise level. Per set: rqa -0.0046, autocorr 0.0000, spectr -0.0012, mix 0.0000, tsfresh 0.0000; children better/worse 8/13. Conclusion: the idea is cl
- **Vary alpha schedule across ensemble maps**: Built the proposed idea: the 30-map vote_links ensemble (quantile-normalized input, size 8, 100 passes) with the alpha schedule varied per map — maps 0-9 use (0.05, 0.01), 10-19 (0.035, 0.007), 20-29 (0.0245, 0.0049) — then the standard spectral reading. Scored: mean 0.8981 vs best 0.9009 (-0.0028, SE 0.0013); losses confined to autocorr (-0.0093) and tsfresh (-0.0046), other sets unchanged. The i
- **Add within-child similarity penalty**: Built the within-child similarity penalty: quantile-normalized features as in best.py, child IDs from 8-row blocks, and a custom SOM loop (replicating train_map) that inflates a row's distance to a prototype by 1.05 whenever that prototype is closer to the row's child-mean than to the row itself, feeding 30 size-8 maps into the vote_links co-association. It runs (7 groups, ~30 s per call in pure P
- **Increase map count to 40 with same settings**: Built: the current best pipeline (quantile-normalize to 2.5 sd, then vote_links with size=8, passes=100) with the one change maps=30 -> maps=40, default initialization kept. Local check on 3 sets x 5 seeds gave +0.0008 mean (noise). Scorer on all five sets: mean 0.9000 vs best 0.9009, difference -0.0009 with SE 0.0008 — no significant change; per-set deltas at most -0.0035 (autocorr) and 0 elsewhe
- **Shrink co-association before spectral**: Built: the best method (quantile-normalized vote_links, 30 maps of size 8, 100 passes) with the co-association matrix symmetrized (S = 0.5*(C+C.T)) and shrunk by adding λ·I with λ = 5·mean_offdiag before the spectral reading (top vectors + k-means + projection for test rows). Local tests on autocorr and spectr gave byte-identical accuracy with and without the boost; the scorer (all five sets) retu
- **Two-step spectral: embed then re-cluster**: I built the two-step spectral refinement on top of the current best (quantile-normalized vote_links, 30 maps, 8x8 grid, 100 passes). Key findings:

1. The literal idea is a mathematical no-op. vote_links already does exactly what the second pass prescribes: it embeds the 432x432 co-association matrix in the top-7 eigenvectors, unit-normalizes the rows, runs k-means (a centroid fixed point), and as
- **Majority-vote across feature-set-independent maps**: Built the idea as specified: qnorm preprocessing (kept from best), split Ztr into 27-column blocks when the width allows it, run 10 short robust maps (size 8, 100 passes) per block to get row-mapped link/co-association matrices, average them, spectral read (top 7 eigenvectors + k-means), test rows assigned via the shared embedding's nearest centroids. Score: mean 0.8970 vs best 0.9009 (-0.0039, SE
- **Lower quantile clip to 2.2**: Built: identical to the current best method (quantile-normalize + vote_links, 30 maps of size 8, 100 passes) but with the quantile clip lowered from 2.5 to 2.2. Scores: mean 0.9012 vs 0.9009 best (+0.0002, standard error 0.0013) — a difference well below the noise threshold of ~0.005, with children split 12 better / 9 worse. The per-set changes are all within ±0.002. Conclusion: the clip value bet
- **Per-set ensemble voting across feature sets**: Built the per-set ensemble: if the scorer ever passes all five feature sets concatenated (135 columns), run the full best pipeline (quantile-norm clip 2.5 + 30 size-8 maps, 100 passes, vote_links) on each 27-column block, align blocks 1-4 to the rqa block by greedy agreement on training rows, then take a majority vote per row with ties broken by rqa. The score came back exactly identical to the cu
- **7x7 map size for vote_links**: Built the stated idea: best.py with the vote_links call changed from size=8 to size=7 (49 nodes instead of 64), keeping maps=30, passes=100, clip=2.5 and the quantile normalization identical. Local check on 5 seeds (jobs=4, all five sets): size 7 mean 0.9030 vs size 8 mean 0.8997 (+0.0033), driven by rqa (+0.009) and autocorr (+0.006), with spectr/mix essentially unchanged or slightly lower. The f
- **Soft assignment co-association via top-2 nodes**: Built the proposed soft co-association method: for each of 30 short robust maps (size 8, 100 passes) on quantile-normalized features (clip 2.5), each row pair got weight 1.0 when they shared their best node and 0.5 when one's best node equalled the other's second-best (capped at 1.0); matrices were averaged over maps, then read with the standard spectral pipeline (top 7 eigenvectors, k-means, test
- **Larger alpha for map diversity**: Built: the current best method (quantile-normalised features, clip 2.5, 30 short robust 8x8 maps voting through co-association + spectral clustering), changed only the SOM schedule to alpha=(0.15, 0.03) instead of (0.05, 0.01) for all 30 maps (vote_links does not take alpha, so the voting loop was reproduced locally with the alpha passed to train_map; everything else identical).

Local check first
- **Child-level quantile normalization**: I built and tested the premise of "child-level quantile normalization" before committing a score call, and found the idea is structurally unimplementable, so I did not score it.

What I tested (movement_lab data, "autocorr" set, no labels used in any method):
1. The idea requires grouping the 432 training rows into 54 children of 8 consecutive rows. But rows are NOT in child order even in load() (
- **Cosine distance instead of Manhattan**: Built the cosine variant: quantile-normalize (clip 2.5), then unit-normalize every row of Ztr and Zte (L2), then vote_links with 30 maps, size 8, 100 passes. It scored mean 0.8671 vs the best 0.9009 — clearly worse (−0.034, ~6 SE), driven mainly by autocorr (−0.117) and mix (−0.041), with rqa/spectr/tsfresh essentially unchanged. Most likely reason (guess): the quantile-transformed features are al
- **Rank-based map winner with soft co-association**: Built the idea: replaced the binary best-node co-association inside the 30-map vote_links with a soft co-association giving each row pair weight 1/(1+rank), where rank is the rank of the second row's best node's distance from the first row's best node on the 8x8 hexagonal lattice, capped at rank 20, symmetrized and averaged over the 30 maps, then the standard spectral reading (top_vectors, unit_ro
- **Test placement by nearest co-association centroid**: Built: the best method (quantile-normalized features, 30 short robust SOM maps of size 8, co-association matrices S and T accumulated from the maps' links) but with test placement replaced: each training group's centroid co-association profile (mean of row-normalized S rows of its members) is computed, and each test row is assigned to the group whose centroid has the highest cosine similarity with
- **Spectral embedding dimensionality sweep**: Built the spectral embedding dimensionality sweep exactly as specified: quantile-normalized features (as in best.py), the same 30 short robust maps building the averaged co-association matrices S (train–train) and T (test–train), then for k=5,6,7,8,9 the top-(k+1) eigenvectors with the leading (degree) vector dropped, rows unit-normalized, k-medoids (pam) into 7 groups, test rows projected into th
- **Iterative co-association refinement**: Built: iterative co-association refinement on top of the best method (quantile-normalised features, 30 robust maps of size 8, 100 passes). I replicated the vote_links map loop to obtain the averaged co-association matrix S (train–train) and T (test–train), took the first-pass groups exactly as vote_links does (kmeans on the spectral embedding of S), refined S by multiplying same-group pairs by 1.5
- **Map grid rotation for diversity**: Built the literal idea: each of the 30 voting maps is trained on an 8x8 hex lattice whose node coordinates are rotated by theta = 2*pi*m/30, with Euclidean node distances (custom train_map copy + vote_links copy, qnorm clip 2.5 kept). Score: mean 0.8986 vs best 0.9009 on the same seeds (-0.0023, SE 0.0008, 1/10 children better-worse) — within seed noise and slightly negative, i.e. no improvement. 
- **Weighted feature block ensemble**: Built the weighted feature-block ensemble: split the 27 columns into 5 blocks, ran the full best pipeline (qnorm clip=2.5, 30 maps size=8, 100 passes) per block to produce co-association matrices, fused them with Frobenius-normalized weights (all 1.0, since the rqa set does not exist inside cluster), then spectral reading (top_vectors + unit_rows + kmeans k=7) and nearest-centre test assignment. I
- **Per-child rank normalization**: Built: replaced the global quantile normalization of best.py with per-block rank normalization — training rows are cut into consecutive blocks of 8 (meant to be one child's segments), each feature is ranked within the block, block ranks are mapped to Gaussian quantiles from a length-8 table; test rows are mapped independently through the global training CDF (required, since a test group may not de
- **Symmetric rank correlation for co-association**: Built: qnorm preprocessing + 30 robust maps (size 8, 100 passes) with the vote_links co-association accumulation, then replaced the raw co-association matrix S by its row-wise Pearson correlation matrix clipped at 0 as the input to the spectral step (top_vectors + k-means); test rows projected into the same spectral space via the links-based T matrix, exactly as in vote_links.

Scores: mean 0.9028
- **Mutual k-NN co-association threshold**: Built the mutual top-K co-association method exactly as specified (30 maps → averaged co-association C, mutual top-K edges with K=12, binary adjacency, spectral clustering), plus a weighted-threshold variant and a K sweep (8–24). Tested locally on autocorr and rqa over 8 folds: binary K=12 gave 0.818/0.578, best variant (K=24) 0.893/0.641, weighted 0.875/0.654 — all below the current best on the s
- **Weighted test placement by co-association group density**: Built the idea literally: qnorm features (clip 2.5) + vote_links(30 maps, size 8) for the training groups gtr, then replaced vote_links' spectral test placement with a weighted kNN placement — for each test row, the top-20 nearest training rows by Manhattan distance vote for their groups with weight 1/(1+rank), argmax wins. Tested locally first (reusing one map per fold): on autocorr+spectr over s
- **Rank-then-Gaussian before clipping**: Built the "Rank-then-Gaussian before clipping" idea: kept the existing quantile-normalisation (rank -> Gaussian quantile table, clip ±2.5) from the current best (mean 0.9009), then applied the power transform sign(v)*|v|^0.7 before clipping, feeding the result into vote_links(30 maps, size 8). The scorer gives mean 0.8905 vs best 0.9009 — a drop of -0.0104 (SE 0.0030), worse on 28 of 36 children, 
- **Ensemble size=6 and size=7 maps**: Built the mixed-resolution ensemble: quantile-normalised features (clip 2.5), then 10 robust SOMs at size 6, 10 at size 7, 10 at size 8 (100 passes each), each contributing a degree-normalised best/second-best-node co-association matrix over rows; the 30 matrices are averaged and read with 7 spectral eigenvectors + k-means, with test rows projected into the same space. Full score: mean 0.9039 vs b
- **Sqrt co-association before spectral**: Built: a vote-of-30-maps co-association clustering (quantile-normalised features, 8x8 hexagonal maps, 100 passes) that, after averaging the co-association matrices into S (and the test-row matrix T), applies the element-wise transform sqrt(S), then the standard spectral reading (degree-normalise, top-7 eigenvectors, unit-normalise, k-means, nearest-centroid for test rows). Tested two placements: (
- **Symmetric quantile transform across train+test**: Built the proposed symmetric quantile transform: concatenate Ztr+Zte, rank all N=432+n_test rows per feature, map ranks to Gaussian quantiles (table of the pooled N), clip at 2.5, split back, then feed into the unchanged vote_links (30 maps, 8x8, 100 passes).

Local testing (movement_lab.score, seeds 0-2): autocorr 0.8981 vs 0.8958 for the current best (+0.002), tsfresh 0.9691 vs 0.9707 (-0.002) —
- **Gaussian kernel instead of Manhattan distances**: Built: the best method (quantile-normalize, then 30 short robust 8x8 maps voting via links) with one change — a Gaussian kernel S = exp(-D²/(2·median(D)²)) on the 432×432 pairwise Manhattan distances of the qnorm'd training rows, thresholded to the top-12 entries per row (rest 0) and symmetrized, multiplied element-wise into each map's co-association contribution before averaging and spectral read
- **Larger map grid with more maps**: Built: vote_links on a 10x10 hexagonal grid (100 nodes) with maps=60, passes=100, on qnorm-clipped (2.5) features — the exact idea stated. Scores on all five feature sets: mean 0.8968 vs the current best 0.9009 (−0.0042, standard error 0.0023), with losses on the weak feature sets (rqa −0.015, autocorr −0.008) and no gain on spectr/mix/tsfresh, plus 3× the runtime. The idea fails. Most likely reas
- **Mutual nearest-neighbour voting for test rows**: Built the proposed method: the 30-map vote_links pipeline (qnorm features, size 8, 100 passes) still produces the 7 training groups, but test rows are placed by a majority vote of their 20 nearest training neighbours (Manhattan distance in the 27-d qnorm space, ties to the lowest group) instead of vote_links' projection onto the spectral embedding and nearest-centroid assignment. Scored on all fiv
- **Drop diagonal from co-association**: Built a replica of vote_links (30 short robust maps, size 8, qnorm clip 2.5) in which the averaged 432x432 co-association matrix S has its diagonal set to zero and is symmetrized before the degree-normalized spectral reading. Scored mean 0.9014 vs best 0.9009 (+0.0005, standard error 0.0006, children better/worse 4/2) — no difference beyond seed noise; only rqa moved (+0.0023), the other four sets
- **Per-row rank normalization before maps**: Built per-row rank normalization: for each row of Ztr/Zte, sort the 27 feature values, map within-row ranks to Gaussian quantiles via the same _quantile_table(27), clip to [-2.5, 2.5], then run the unchanged 30-map vote (size=8, passes=100). Scored mean accuracy 0.8685 vs the current best 0.9009 — clearly worse (−0.0324, 43 children worse vs 9 better). It helped only on rqa (+0.024) and marginally
- **Train maps on PCA-reduced features**: Built: after _qnorm(Ztr, Zte, 2.5), PCA on Ztr (centering, eigh of covariance, keep top components covering 80% of variance capped at 10 — in practice only 3–8 components per feature set), project both parts, then vote_links(maps=30, size=8, passes=100) as in the best method. Tested locally on "autocorr" with seeds 1–3: PCA version 0.779 vs base 0.900 — a 0.12 drop, many times the seed-to-seed noi
- **Distance-weighted co-association matrix**: Built the distance-weighted co-association version of the vote pipeline: instead of binary co-association from links(), each of 30 maps contributed weight 1 − d(W_i,W_j)/max prototype distance for every row pair sharing its node assignment (test rows projected through the same node-weight matrix), then spectral clustering of the averaged matrix, as in vote_links. Local paired test on autocorr (3 s
- **Larger spectral embedding with normalized cut**: Built the proposed method: the 30-map co-association accumulation of vote_links, symmetrized, then top_vectors with k=15 eigenvectors instead of 7, unit-normalized embedding, 7 centroids initialized by farthest-point sampling (start: row farthest from the embedding mean), iterated nearest-centroid assignment until stable, test rows projected into the 15-dim embedding and assigned to the nearest tr
- **Asymmetric co-association weight from co-rank**: Built: replicated vote_links' 30-map co-association accumulation, then replaced the averaged matrix S with a rank-based reweighting C_new[i,j] = 1/(1+R[i,j]) + 1/(1+R[j,i]) (R = per-row co-association ranks, symmetrized), followed by the same spectral clustering of S and projection of test rows. Score: mean 0.8961 vs best 0.9009 (-0.0049), slightly worse on every one of the five feature sets (rqa 
- **Per-map quality weighting in ensemble**: Built per-map quality weighting in the 30-map vote_links ensemble: for each map, good_count = number of rows whose Manhattan distance to the best prototype beats the second-best by > 0.5; each map's co-association matrix is weighted by softmax(-0.5*(N-good_count)/N), normalized to sum 1, and the weighted average replaces the plain average. Everything else (quantile normalization clipped at 2.5, 30
- **Cluster-size-aware test assignment via group prior**: Built the proposed method: quantile-normalized features, then vote_links (maps=30, size=8, passes=100) as in the current best, and a two-pass test reassignment in which each test row goes to the training-group centroid (Manhattan distance in quantile space) minimizing distance minus 0.3*log(group size). It runs fast (0.4 s per fold) and yields 7 training and 7 test groups deterministically.

Score
- **Train maps on Gaussian-rank-normalized per-column**: Built: replaced the hard ±2.5 clip in the rank→Gaussian quantile normalization of best.py with a smooth taper v*exp(-0.5*max(0,|v|-2)^2) before the 30-map size-8 vote_links clustering. Scores: mean 0.9012 vs best 0.9009 (+0.0002, se 0.0019) — indistinguishable from the current best; only tsfresh moved (+0.0035), all other sets within ±0.0023. Fold-level checks on autocorr (18 folds) showed identic
- **Exponent-weighted co-association matrix**: Built the exponent-weighted co-association method: 30 short robust maps (size 8, 100 passes) on quantile-normalized features vote raw same-group counts C (432x432), then C^2, symmetrized, spectral reading via top_vectors + k-means, with test rows embedded in the same eigenspace. Official score: mean 0.8958 vs current best 0.9009 (-0.0051, se 0.0017), losing on 22 of 30 children comparisons, worst 
- **Rank-weighted test placement via group medoids**: Built the proposed change on top of best.py (qnorm + vote_links): after vote_links produces the training groups, each test row is assigned to the group whose component-wise median feature vector (27-dim, on qnorm features) is closest in Manhattan distance, replacing vote_links' spectral centroid projection.

Result: mean accuracy 0.8725 vs 0.9009 for the current best on the same seeds (-0.0285, SE
- **Symmetric co-association with degree normalization**: Built the proposed method: kept the best pipeline (quantile-normalized features, 30 short robust 8x8 SOMs), but instead of normalizing each map's link matrix by its degrees, accumulated the RAW co-association counts C over the 30 maps (train-train S and test-train T), then applied a single symmetric degree normalization S[i,j] = C[i,j]/sqrt(d_i*d_j) with d_i the row sums, zeroed the diagonal (alre
- **Feature selection by variance across maps**: Built the proposed method: qnorm (clip 2.5) both parts, a preliminary vote_links run (30 maps, size 8, 100 passes) to get 7 preliminary training groups, then per-feature ratio = median between-group / median within-group pairwise Manhattan distance (pooled over all pairs, computed on the qnorm data), keeping the top 15 features, then a final vote_links run on those 15 features with identical param
- **Trimmed-mean centroid test placement**: Built: kept the best method's qnorm + vote_links (30 maps, size 8) training grouping, and replaced only the test placement. Each test row is assigned to the group whose 10 nearest training rows (Manhattan distance on qnorm features) have the smallest Manhattan distance to their per-feature median (trimmed-mean centroid). Verified it runs (~2 s per fold, 7 groups, deterministic, per-row placement).
- **Row-wise feature scaling before maps**: Built the proposed method: after _qnorm(Ztr, Zte, 2.5), each row of Ztr and Zte is divided by its own MAD (median absolute deviation over the 27 features, floored at 1e-3) and re-clipped to [-2.5, 2.5], then the unchanged vote_links (30 maps, size 8, 100 passes) runs on the result. No score call was needed: local comparisons against the current best on identical rows and seeds show a large, consis
- **Two-resolution co-association averaging**: Built two-resolution co-association averaging on top of the current best (qnorm clip 2.5 + vote_links-style reading): 15 coarse size-7 maps and 15 fine size-9 maps, each pulling rows into a node-link similarity (links + diagonal counts, row-normalized), with the two row-level co-associations averaged over the same 30-map budget, then the usual spectral read (top_vectors + k-means + test projection
- **Stability-selected test assignment**: Built the stability-selected test assignment: after vote_links (quantile-normalized, 30 maps, size 8), each test row's top-15 training neighbours by Manhattan distance; if ≥10 share one group, that group overrides vote_links' assignment, otherwise the original is kept. The scorer gives mean 0.9007 vs best 0.9009 (-0.0002, SE 0.0013) — a statistical no-op. Reason: the override is redundant. On a ch
- **Row-adaptive clipping before maps**: Built row-adaptive clipping before the vote_links maps. As literally specified (adaptive bound applied after the fixed 2.5 clip) it is a no-op: _qnorm already clips to ±2.5, so widening the bound changes nothing — score identical to baseline (mean 0.9009, +0.0000 on all sets). The corrected version (qnorm without a pre-clip, then per-row bound max(2.5, 1.5·median|row|)) scored mean 0.8993, i.e. −0
- **Two-stage co-association with task-count prior**: Built a two-stage co-association assignment on top of the current best (quantile-normalized features, 30 short 8x8 robust maps). Training groups still come from spectral clustering of the map co-association S, but test rows are no longer placed by the nearest spectral centroid; each is assigned to the group maximizing the mean co-association C[j, i in g] divided by n_g, times the mild size prior (
- **Local density reweighting of co-association**: Built the density-reweighting idea: replicated the best method's 30-map vote pipeline (qnorm clip 2.5, size-8 maps, 100 passes), computed each row's local density as the sum of its top-20 co-association entries, rescaled rows by (density/median)^-0.3 (also for test rows via their T-densities), then did the usual spectral reading and nearest-centre assignment. Scored across all five sets: mean 0.90
- **Subsample training rows for map diversity**: Built: the current best method (qnorm clip 2.5 + 30 short robust 8x8 maps, links reader, spectral clustering) with the ONE change of the idea — each map trains on a random 80% subset of the 432 training rows, while the co-association matrix is built from all rows (best/second-best nodes found by distance to the trained prototypes). All other parameters identical (size=8, passes=100, maps=30).

Sco
- **Bootstrap co-association averaging**: Built a median-of-blocks variant of vote_links: the 30 maps' normalized co-association matrices are computed per map, averaged within 10 non-overlapping blocks of 3 maps, and combined across blocks with the element-wise median (instead of the plain mean over 30 maps); the same median matrix projects the test rows. Built on top of the current best (quantile-normalized features at clip 2.5, 30 maps 
- **Cosine similarity on co-association rows**: Built: kept the best method's pipeline (quantile-normalize features to ±2.5 sd, 30 robust 8x8 maps of 100 passes vote into an averaged co-association matrix S and a test-to-train matrix T), then changed only the spectral step: symmetrized S, replaced it with the 432x432 cosine similarity between its rows (unit-row dot products), fed that matrix to top_vectors(k=7), clustered with k-means, and embe
- **Prototype-based map diversity via feature jitter**: Built a feature-jitter variant of the current best vote_links method: instead of training all 30 maps on the full 27-feature qnorm matrix, each map m was trained on a random 20-of-27 feature subset (seeded, deterministic), with co-association matrices built and averaged exactly as in vote_links (maps=30, size=8, passes=100, qnorm clip 2.5). It runs in ~19 s for the full scoring. The fixed scorer g
- **Laplacian-smoothed spectral embedding**: Built: kept the current best (quantile-normalized vote_links, maps=30, size=8, passes=100) and added one Laplacian-style row-smoothing step on the training co-association matrix S before extracting eigenvectors — each row replaced by 0.7*S[i,:] + 0.3*mean of its 5 most-similar rows (the literal "nearest 5 by S[i,:]", self included), then top_vectors(k=7) and the usual test projection.

Scores: on 
- **Feature-wise clip before quantile transform**: Built the proposed method: before the Gaussian quantile transform (_qnorm with clip=2.5), each column of Ztr/Zte is clipped to ±3 scaled-MAD (median ± 3×1.4826×MAD from the training column median, falling back to sd when MAD=0) from the current best (vote_links, 30 maps, size 8), keeping everything else unchanged. Local check on autocorr and rqa showed tiny positive deltas (+0.0008, +0.0023), but 
