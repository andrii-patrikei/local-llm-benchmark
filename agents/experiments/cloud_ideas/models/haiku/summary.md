# Improvement run haiku

20 ideas in 113.3 minutes (11 of the models per hour), 1 agents, ideas by Claude Haiku 5.5. Start 0.8871, best now 0.8871 (search seeds; this number is optimistic, --final is the honest one). Two processor cores in the cloud, shared by all models, so the minutes say little.

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 20 | 20 | 4 | 0 | +0.0012 |
| dice (random settings) | 0 | 0 | 0 | 0 | none |

## Who had the good ideas in this run?

| Team | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| all experts | 16 | 0 | 0 | 16 | **0** (0%) | 0 | -0.68 | +0.12 |
| arch | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.01 | +0.00 |
| bio | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.29 | -0.09 |
| general | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -0.11 | +0.09 |
| lit | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -0.14 | +0.09 |
| math | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -0.98 | +0.12 |
| phys | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -1.44 | +0.00 |

Do not rank yet: one team has only 2 built ideas.

Hit: better than the best method of that moment on the search seeds, and again on up to 20 fresh seeds by more than two standard errors. An idea without any effect passes in 1 of 100 cases. Gains are points on the search seeds. All runs together: experts.md in the results.

| Role | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| arch_engineer | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.01 | +0.00 |
| bio_neuroscientist | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.29 | -0.09 |
| general | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -0.11 | +0.09 |
| lit_narrators | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.30 | -0.29 |
| lit_translator | 2 | 0 | 0 | 2 | **0** (0%) | 0 | +0.03 | +0.09 |
| math_dynamics | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -1.68 | +0.12 |
| math_geometry | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.29 | +0.12 |
| phys_matter | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.26 | -0.26 |
| phys_measurement | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -2.62 | +0.00 |

Do not rank yet: one role has only 2 built ideas.

| Part | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| distance | 1 | 0 | 0 | 1 | **0** (0%) | 0 | -3.47 | -3.47 |
| features | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -2.78 | -0.32 |
| groups | 5 | 0 | 0 | 5 | **0** (0%) | 0 | -0.12 | +0.12 |
| links | 5 | 0 | 0 | 5 | **0** (0%) | 0 | -0.08 | +0.09 |
| placing | 3 | 0 | 0 | 3 | **0** (0%) | 0 | -0.22 | +0.09 |
| training | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -0.16 | +0.12 |

Do not rank yet: one part has only 1 built ideas.

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 105 | Fatigue on frequent winners during map training | bio_neuroscientist | 1 | -0.0049 | not run |  | no |
| 106 | Count links only for near second-best nodes | bio_neuroscientist | 1 | -0.0009 | not run |  | no |
| 107 | Momentum in map training to pass small bumps | phys_matter | 1 | -0.0026 | not run |  | no |
| 108 | Diffusion-time weighting of the spectral embedding | phys_matter | 1 | -0.0026 | not run |  | no |
| 109 | Place test rows by vote of nearest training rows in the embedding | general | 1 | -0.0006 | not run |  | no |
| 110 | Smooth the link matrix over grid neighbours | general | 1 | +0.0009 | -0.0013 (0.0013) | 14 / 19 | no |
| 111 | Fit group centres only on segments both halves agree on | lit_translator | 1 | -0.0003 | not run |  | no |
| 112 | Place test rows by mean link affinity per group | lit_translator | 1 | +0.0009 | +0.0004 (0.0004) | 6 / 3 | no |
| 113 | Refit k-means centres on the strongest rows only | arch_engineer | 1 | -0.0003 | not run |  | no |
| 114 | Tie empty map nodes to their nearest used node | arch_engineer | 1 | +0.0000 | not run |  | no |
| 115 | Square the co-association matrix before the eigen step | general | 1 | -0.0009 | not run |  | no |
| 116 | Average-linkage merge instead of k-means on the embedding | general | 1 | -0.0038 | not run |  | no |
| 117 | Average each map's prototypes over its last passes | math_dynamics | 1 | +0.0012 | +0.0002 (0.0010) | 14 / 15 | no |
| 118 | Blend the map co-association with raw feature closeness | math_dynamics | 1 | -0.0347 | not run |  | no |
| 119 | Smooth the spectral rows over mutual neighbours first | math_geometry | 1 | +0.0012 | -0.0001 (0.0002) | 1 / 2 | no |
| 120 | Place test rows by distance relative to group spread | math_geometry | 1 | -0.0069 | not run |  | no |
| 121 | Drop one feature from each highly correlated pair | lit_narrators | 1 | -0.0032 | not run |  | no |
| 122 | Shared-neighbour similarity for the co-association matrix | lit_narrators | 1 | -0.0029 | not run |  | no |
| 123 | Keep extreme training rows out of map training only | phys_measurement | 1 | +0.0000 | not run |  | no |
| 124 | Keep only the strong principal directions of features | phys_measurement | 1 | -0.0524 | not run |  | no |

Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.

- **Fatigue on frequent winners during map training**: Built train_map_fatigue (copy of the robust train_map; each node's win count resets every pass, and the winner minimises Manhattan distance plus a penalty 0.5*s*(c_j/(mean c+1)-1)) inside the vote_links scheme with maps=20, size=7, passes=200 and clip to plus or minus 2. Smoke test ran in 16 s per fold with 7 groups. Score: mean 0.8822 vs best 0.8872 (-0.0049, SE 0.0031; children better/worse 11/1
- **Count links only for near second-best nodes**: Built links_strong (same as links, but a row adds its best-second link only when the second-best Manhattan distance is at most 1.5 times the best) inside the vote_links scheme with maps=20, size=7, passes=200 and clip to plus or minus 2. Smoke test on one rqa fold: 7 groups, repeatable. Score: mean 0.8863 vs best 0.8872 (-0.0009, SE 0.0010; children better/worse 3/5); rqa 0.8084 (-0.0023), autocor
- **Momentum in map training to pass small bumps**: Built train_map_mom: the robust train_map schedule (Manhattan winner, pull clipped at one sd, same radius and step size) with a velocity per node, V = 0.5*V + pull for the nodes near the winner, then W += V. Used inside the vote_links scheme with maps=20, size=7, passes=200, clip to plus or minus 2. Smoke test on one rqa fold: 7 groups, repeatable, about 11 s per run. Score: mean 0.8845 vs best 0.
- **Diffusion-time weighting of the spectral embedding**: Built a copy of vote_links in which the 7 leading eigenvectors are weighted by (w/max w)^4 before k-means (and for the test rows, with the same division by w as before). Everything else unchanged: maps=20, size=7, passes=200, clip to plus or minus 2. Smoke test on one rqa fold: 7 groups, repeatable, under 1 s per run. Score: mean 0.8845 vs best 0.8872 (-0.0026, SE 0.0017; children better/worse 6/1
- **Place test rows by vote of nearest training rows in the embedding**: Built cand.py: same vote_links steps, but test rows are placed by majority vote of their 7 nearest training rows in the unit-row embedding (ties to the nearest), instead of the nearest k-means centre. Ran on rqa seed 1 (0.801, 7 groups, 3.5 s). Full score: mean 0.8866 vs best 0.8872 (-0.0006, SE 0.0012, 6 children better / 7 worse); rqa 0.8096 (-0.0012), autocorr 0.9635 (+0.0000). No gain. Most li
- **Smooth the link matrix over grid neighbours**: Built cand.py: vote_links with the link matrix C smoothed over the 6 hexagonal neighbours, C = C + 0.1*(N@C + C@N), used for degrees and Q. Runs in about 3.8 s on rqa seed 1 (7 groups). Full score: mean 0.8880 vs best 0.8872 (+0.0009, SE 0.0029, 8 children better / 12 worse); rqa 0.8177 (+0.0069), autocorr 0.9583 (-0.0052). Mixed result, no clear gain, so I did not tune the weight or run further l
- **Fit group centres only on segments both halves agree on**: Built cand.py: vote_links where the 20 maps are split into two halves (SA, SB; full S = their average). Each half gives its own kmeans grouping of the training rows; groups matched greedily by overlap; rows where the matched labels agree are 'agreed'. Group centres (in the full embedding, unit_rows(U)) are the mean over agreed rows of each group; test rows go to the nearest centre. Runs in about 4
- **Place test rows by mean link affinity per group**: Built cand.py: vote_links with the placing step replaced. Test rows are scored per group by the mean of their row-normalised affinity T to the training rows of that group, and take the argmax. Ran on rqa seed 1 (0.808, 3.5 s). Full score: mean 0.8880 vs best 0.8872 (+0.0009, SE 0.0011, 5 children better / 4 worse); rqa 0.8142 (+0.0035), autocorr 0.9618 (-0.0017). Within noise, not a clear gain, so
- **Refit k-means centres on the strongest rows only**: Built refit.py: vote_links unchanged up to kmeans; then margin = own-centre / nearest-other-centre distance, keep rows with margin at or below the median, recentre each group on its kept rows, and place training and test rows with the new centres. Runs in about 4 s per set and seed. Score: mean 0.8869 vs best 0.8872 (-0.0003, within noise; rqa 0.8102 -0.0006, autocorr 0.9635 +0.0000). Not an impro
- **Tie empty map nodes to their nearest used node**: Built tie.py: vote_links unchanged except that after C = links + diag, every node with zero total links is tied to its nearest loaded node on the lattice with weight 1 (both directions). Runs in about 3.5 s per set and seed. Score: mean 0.8872, identical to best (rqa 0.8108 +0.0000, autocorr 0.9635 +0.0000; children better/worse 0/0). No change. Most likely reason (guess): with 20 maps of 49 nodes
- **Square the co-association matrix before the eigen step**: Built square.py: vote_links unchanged except S = S @ S / len(S) before top_vectors (test placement unchanged). Runs in about 3.7 s per set and seed. Score: mean 0.8863 vs best 0.8872 (-0.0009, standard error 0.0008; rqa 0.8084 -0.0023; autocorr 0.9641 +0.0006; children better/worse 2/5). Not an improvement, and the difference is within noise. Most likely reason (guess): squaring the co-association
- **Average-linkage merge instead of k-means on the embedding**: Built avg_link.py: vote_links unchanged except the k-means line is replaced by bottom-up average linkage on the unit rows of U (merge the closest pair of groups until 7 remain), with the group means as centres; the test placement is unchanged. Runs in about 4 s per set and seed. Score: mean 0.8834 vs best 0.8872 (-0.0038, standard error 0.0023; rqa 0.8032 -0.0075; autocorr 0.9635 +0.0000; children
- **Average each map's prototypes over its last passes**: train_map_avg (average of prototypes over the last 30 percent of passes). Score: mean 0.8883 vs 0.8872 best (+0.0012, below 0.005, no clear gain); rqa 0.8113 (+0.0006), autocorr 0.9653 (+0.0017). Most likely reason (guess): late passes move the prototypes little, so the average is nearly the final map.
- **Blend the map co-association with raw feature closeness**: Built vote_links with S replaced by 0.8*S + 0.2*K, where K = exp(-D/h), D = Manhattan distances between training rows, h = median off-diagonal distance. Everything else unchanged (20 maps, size 7, 200 passes, 7 groups). Ran in about 4 s on rqa, seed 1, with 7 groups. Score on search seeds: mean 0.8524 vs 0.8872 best (-0.0347, standard error 0.0079; children better/worse 10/33); rqa 0.7882 (-0.0226
- **Smooth the spectral rows over mutual neighbours first**: Built vote_links with one extra step before kmeans: Un = unit rows of U; mutual 7-nearest-neighbour graph on Un (Euclidean); each row replaced by the mean of itself and its mutual neighbours; unit_rows; kmeans on that. Test placement unchanged (uses the centres from this step). Ran in about 4 s on rqa seed 1 with 7 groups. Score on search seeds: mean 0.8883 vs 0.8872 best (+0.0012, standard error 
- **Place test rows by distance relative to group spread**: Built vote_links with the training labels and centres unchanged. Each group j gets radius r_j = median Euclidean distance from its training rows (unit rows of U) to its centre. A test row goes to the group that minimises distance to centre divided by r_j. Ran in about 7 s on rqa seed 1 with 7 groups. Score on search seeds: mean 0.8802 vs 0.8872 best (-0.0069, standard error 0.0029; children better
- **Drop one feature from each highly correlated pair**: Built: inside cluster(), the 27 columns of Ztr are checked pairwise on the training rows only, and a column is dropped when |corr| > 0.9 with an earlier column that is still kept (a greedy reading of 'one from each pair'). The reduced matrices then go through the unchanged clip and vote_links. Test: runs in about 0.3 s on one split, 7 groups. Score: mean 0.8840 vs 0.8872 (-0.0032, below noise), rq
- **Shared-neighbour similarity for the co-association matrix**: Built: in vote_links, after the 20 maps give S, each row keeps its 10 largest entries (0/1 matrix Kn), SNN = Kn @ Kn.T / 10, and S_new = S + 0.5 * SNN goes into top_vectors and kmeans. The test-side T and the rest are unchanged. Test: runs in about 0.4 s on one split, 7 groups. Score: mean 0.8843 vs 0.8872 (-0.0029), rqa 0.8056 (-0.0052), autocorr 0.9630 (-0.0006); 2 children better, 12 worse. Mos
- **Keep extreme training rows out of map training only**: Built: a pilot map (7x7, 50 passes) on the training rows gives each row its distance to the nearest node. Rows above the 97.5th percentile are marked extreme and left out of the training of the 20 maps only; all rows are still assigned, linked and placed as before. Test: runs in about 0.4 s on one split, 7 groups. Score: mean 0.8872 vs 0.8872 (+0.0000, standard error 0.0021), rqa 0.8067 (-0.0041),
- **Keep only the strong principal directions of features**: Built: principal components of the training rows (centred), eigenvectors sorted by eigenvalue, kept up to the first point where the cumulative share reaches 0.95 (9 of 27 components). Train and test rows are projected onto them without rescaling, clipped to -2..2, then vote_links runs unchanged. Test: runs in about 0.2 s on one split, 7 groups. Score: mean 0.8348 vs 0.8872 (-0.0524, standard error
