# Improvement run qwen4_35b_a3b_thinking

20 ideas in 33.5 minutes (36 of the models per hour), 1 agents, ideas by Qwen4-35B-A3B, thinking. Start 0.8871, best now 0.9187 (search seeds; this number is optimistic, --final is the honest one). Processor: limit 4.6 GHz, really 4.03 GHz on average, 57 °C on average, 87 °C at most.

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 20 | 18 | 4 | 1 | +0.0315 |
| dice (random settings) | 0 | 0 | 0 | 0 | none |

## Who had the good ideas in this run?

| Team | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| phys | 4 | 0 | 4 | **1** (25%) | 1 | -0.23 | +3.15 |
| all experts | 16 | 0 | 16 | **1** (6%) | 1 | -0.65 | +3.15 |
| arch | 2 | 0 | 2 | **0** (0%) | 0 | -0.19 | +0.00 |
| bio | 2 | 0 | 2 | **0** (0%) | 0 | -5.24 | -5.24 |
| general | 4 | 0 | 4 | **0** (0%) | 0 | -1.65 | +0.09 |
| lit | 4 | 0 | 4 | **0** (0%) | 0 | -0.26 | +0.09 |
| math | 4 | 0 | 4 | **0** (0%) | 0 | -0.54 | +0.00 |

Do not rank yet: one team has only 2 built ideas.

Hit: better than the best method of that moment on the search seeds, and again on up to 20 fresh seeds by more than two standard errors. An idea without any effect passes in 1 of 100 cases. Gains are points on the search seeds. All runs together: experts.md in the results.

| Role | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| phys_measurement | 2 | 0 | 2 | **1** (50%) | 1 | +1.45 | +3.15 |
| arch_engineer | 2 | 0 | 2 | **0** (0%) | 0 | -0.19 | +0.00 |
| bio_neuroscientist | 2 | 0 | 2 | **0** (0%) | 0 | -5.24 | -5.24 |
| general | 4 | 0 | 4 | **0** (0%) | 0 | -1.65 | +0.09 |
| lit_narrators | 2 | 0 | 2 | **0** (0%) | 0 | +0.03 | +0.09 |
| lit_translator | 2 | 0 | 2 | **0** (0%) | 0 | -0.55 | -0.49 |
| math_dynamics | 2 | 0 | 2 | **0** (0%) | 0 | -0.88 | +0.00 |
| math_geometry | 2 | 0 | 2 | **0** (0%) | 0 | -0.20 | -0.06 |
| phys_matter | 2 | 0 | 2 | **0** (0%) | 0 | -1.91 | -1.16 |

Do not rank yet: one role has only 2 built ideas.

| Part | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| features | 3 | 0 | 3 | **1** (33%) | 1 | +0.25 | +3.15 |
| distance | 1 | 0 | 1 | **0** (0%) | 0 |  | |
| groups | 6 | 0 | 6 | **0** (0%) | 0 | -2.09 | +0.03 |
| links | 4 | 0 | 4 | **0** (0%) | 0 | -0.16 | +0.00 |
| placing | 2 | 0 | 2 | **0** (0%) | 0 | +0.01 | +0.09 |
| training | 3 | 0 | 3 | **0** (0%) | 0 | -0.71 | -0.38 |
| voting | 1 | 0 | 1 | **0** (0%) | 0 | +0.09 | +0.09 |

Do not rank yet: one part has only 1 built ideas.

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 105 | Prune duplicate map territories | bio_neuroscientist | 1 | -0.0524 | not run |  | no |
| 106 | Cap segment total drive | bio_neuroscientist | 0 | dropped by the agent after its own tests | not run |  | no |
| 107 | Stiff sheet for vote maps | phys_matter | 1 | -0.0116 | not run |  | no |
| 108 | Diffuse features before voting | phys_matter | 1 | -0.0266 | not run |  | no |
| 109 | Merge split crawling by coherence | general | 1 | -0.0506 | not run |  | no |
| 110 | Assign test by vote mass | general | 1 | +0.0009 | -0.0005 (0.0004) | 4 / 7 | no |
| 111 | Vote over two map accents | lit_translator | 1 | -0.0061 | not run |  | no |
| 112 | Fine groups merged by vote | lit_translator | 1 | -0.0049 | not run |  | no |
| 113 | Weight modes by eigenvalue | arch_engineer | 1 | +0.0000 | not run |  | no |
| 114 | Covered prototype start | arch_engineer | 1 | -0.0038 | not run |  | no |
| 115 | Soft node votes | general | 0 | dropped by the agent after its own tests | not run |  | no |
| 116 | Conservative neighbor relabeling | general | 1 | +0.0003 | -0.0002 (0.0001) | 0 / 2 | no |
| 117 | Cloud-averaged node votes | math_dynamics | 1 | +0.0000 | +0.0003 (0.0004) | 9 / 6 | no |
| 118 | Consensus k-means partition | math_dynamics | 1 | -0.0176 | not run |  | no |
| 119 | Local majority for test rows | math_geometry | 1 | -0.0006 | not run |  | no |
| 120 | Require common-neighbor support | math_geometry | 1 | -0.0035 | not run |  | no |
| 121 | Add third and fourth witnesses | lit_narrators | 1 | -0.0003 | not run |  | no |
| 122 | Trim map-specific outliers | lit_narrators | 1 | +0.0009 | +0.0001 (0.0006) | 7 / 8 | no |
| 123 | Margin-calibrated links | phys_measurement | 1 | -0.0026 | not run |  | no |
| 124 | Remove common movement axis | phys_measurement | 1 | +0.0315 | +0.0081 (0.0021) | 34 / 10 | **yes** |

Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.

- **Prune duplicate map territories**: Built the idea exactly as described: the 20-map vote similarity (size 7, passes 200) is read with 8 spectral clusters instead of 7, test rows are mapped with the same top-vector/centres rule, then the pair of 8-clusters whose mean vectors in Ztr are closest (Manhattan) is merged and the remaining labels renumbered to 7.

Score: mean 0.8348 vs best 0.8872; rqa 0.7066 (-0.1042, 0/48 children better)
- **Cap segment total drive**: Built the gain-control version: before the existing clip and vote_links(maps=20, size=7, passes=200), each training row was scaled by min(1, median(|Ztr|.sum(1))/|row|) and each test row by the same training median. It runs fast and produces 7 groups. Local comparison on rqa+autocorr over seeds 0-2: best mean 0.8835 (rqa 0.8032, autocorr 0.9637) vs gain-control mean 0.8329 (rqa 0.8133, autocorr 0.
- **Stiff sheet for vote maps**: Built: vote_links copied into cluster() with all 20 short maps trained classically (train_map(..., size=7, passes=200, robust=False)) instead of robustly; clipping at 2 sd, Manhattan links, S/T construction, top_vectors, kmeans and test projection unchanged. Result: mean 0.8756 vs best 0.8872 (rqa 0.7870, -0.0237; autocorr 0.9641, +0.0006) — clearly worse on the weak set, neutral on the strong one
- **Diffuse features before voting**: Built the diffusion idea: after np.clip, computed a 5-NN Gaussian kernel (sigma = median of 5th-nearest-neighbor distances), row-normalized it, and blended each row 50% with its kernel-averaged neighborhood (test rows blended with the smoothed training rows), then ran the existing vote_links(20 maps, size 7, passes 200). Score on the fixed scorer: mean 0.8605 vs best 0.8872 (-0.027), rqa -0.041, a
- **Merge split crawling by coherence**: Built the coherence split-merge repair on top of vote_links (maps=20, size=7, passes=200, clipped): build S/T exactly as vote_links, take top_vectors(S,7) -> unit rows -> kmeans 7 groups; compute within-group coherence Cg = mean S over each group's rows; split the least-coherent group into two with kmeans(...,2); then merge the pair with the highest between-group mean S (excluding the split pair);
- **Assign test by vote mass**: Built exactly the proposed idea: same 20 short robust maps (size 7, 200 passes, clipping at ±2) as vote_links, then instead of the eigenvalue-weighted spectral projection V for test rows, row-normalized T (A = T / row sums) and assigned each test row to the group with the highest mean vote mass A[i, lab==g] over its training rows. Local runs on rqa+autocorr seed 1 also tested sum and max aggregati
- **Vote over two map accents**: Built: a copy of vote_links (clip ±2, maps=20, size=7, passes=200) in which the map loop alternates the accent — even i trained with robust=True (Manhattan winner, pull clipped at 1 sd), odd i with robust=False (Euclidean winner, full pull) — while S, T, top_vectors(7), kmeans and the test projection stay exactly as in vote_links.

Scores (same seeds as the current best, mean 0.8872): mean 0.8811 
- **Fine groups merged by vote**: Built: exactly vote_links (maps=20, size=7, passes=200, clip ±2) to get S and T, then top_vectors(S,10) + unit_rows + kmeans into 10 groups; iteratively merged the pair with the largest mean vote similarity M[i,j]=mean(S[ix_(i,j)]) until 7 groups remained, relabelled; test rows assigned to the nearest merged-group centre (mean of unit rows), using the same V projection as vote_links. Result: mean 
- **Weight modes by eigenvalue**: Built the eigenvalue-weighted variant of vote_links (maps=20, size=7, passes=200, clip [-2,2]): after top_vectors(S,7) the unit rows were scaled by sqrt(max(eigenvalue,0)) and k-means was run in that weighted space; the seven centres are the means of the unweighted unit rows in each group, and test rows are projected with the existing V and assigned by nearest centre. Scored on rqa and autocorr (s
- **Covered prototype start**: Built: kept clipping and all vote_links settings (maps=20, size=7, passes=200), but replaced each map's random prototype init with farthest-point sampling of 49 rows (first the row farthest from the column mean, then rows with the largest smallest Manhattan distance), plus 0.05*randn noise, then ran train_map's robust SOM loop with the same pick sequence. Local check on rqa/autocorr seeds 0-2 was 
- **Soft node votes**: Built "soft node votes": copied vote_links (clip ±2, 20 maps, size 7, 200 passes) but replaced the hard best/second-node link matrix with softmax prototype weights (tau = 0.5*median of each row's second-best distance, row-normalized), accumulating S += Ptr@Ptr.T/maps and T += Pte@Ptr.T/maps, then the same top_vectors/kmeans/V projection. It runs fast (~1.4 s per split) and is deterministic. Scores
- **Conservative neighbor relabeling**: Built the conservative neighbor relabeling idea on top of the clipped vote_links method: the same 20 robust 7x7 maps give S and T; initial labels come from top_vectors(S,7), unit_rows and kmeans; then two synchronous passes relabel each training row by the majority label among its 12 largest-S neighbours, with +2 added to its own label and ties going to the own label; test rows use the existing V 
- **Cloud-averaged node votes**: Built "cloud-averaged node votes": kept np.clip and vote_links(maps=20, size=7, passes=200), but after each train_map made 4 perturbed prototype sets W_m = W + 0.10*s*randn (s = sqrt(mean feature variance), rng = default_rng(1000*seed+i)), recomputed a_m/b_m, links-based C_m and Q_m, and accumulated the induced votes S and T over all 80 clouds, then read groups exactly as vote_links (top_vectors, 
- **Consensus k-means partition**: Built the consensus k-means partition on top of the current best clipped vote_links method (20 maps, size 7, passes 200): identical S and T matrices, U = unit_rows(top_vectors(S,7)[1]), then 30 one-start k-means partitions (kmeans(U,7,1000*seed+r,starts=1,rounds=100)), a co-membership consensus matrix M/30, selection of the run with the largest within-consensus score M[i, lab_i].sum(), centres rec
- **Local majority for test rows**: Built: vote_links body (20 short 7x7 maps, S/T link matrices, top_vectors, k-means) with the nearest-centre test rule replaced by a local majority vote — for each test row, the 9 nearest training rows in the 7-dim spectral embedding (V vs unit(U)), weighted 1/(distance+1e-6), summed per group label. Runs fast (~0.3 s per fold), always 7 groups, deterministic.

Scores: mean 0.8866 vs best 0.8872 (-
- **Require common-neighbor support**: I copied vote_links (clip at ±2, 20 short robust 7x7 maps, passes=200) and, after accumulating S over all maps, symmetrized it, built a neighbor mask N keeping the six largest positive off-diagonal entries per row, computed the common-neighbor matrix M = N@N / min(deg_i, deg_j) with diagonal set to 1, and replaced S by S*(0.5+M) before top_vectors/kmeans and the same T projection for test rows. It
- **Add third and fourth witnesses**: Built the specified variant: the vote_links loop (maps=20, size=7, passes=200, clip ±2) replaced with a 4-witness node-link matrix — for every pair p<q among the best four nodes of each training row, C[u,v] and C[v,u] get weight 2.0/q, plus the 2×bincount diagonal, then the usual spectral embedding and k-means reading. Verified it runs fast (~2 s) and gives 7 groups. Official score on rqa+autocorr
- **Trim map-specific outliers**: Built the trimmed-consensus version of vote_links: instead of averaging the 20 map co-membership matrices S and T entrywise, I stacked all 20 per-map Q matrices and, for each entry, sorted across maps, dropped the 3 smallest and 3 largest, and averaged the remaining 14 (keeping the clip to ±2, maps=20, size=7, passes=200, top_vectors/kmeans/V-projection unchanged). Runs fast and gives 7 groups. Th
- **Margin-calibrated links**: Built margin-calibrated links: kept vote_links (clip ±2, 20 maps, size 7, 200 passes) but replaced the raw off-diagonal link counts with per-row margin-weighted votes, margin = (D_second - D_best)/(D_second + D_best + 1e-9) added to C[a,b] and C[b,a], plus the same diagonal boost 2.0*bincount(a). Tested locally (rqa/autocorr seed 1: -0.007 / +0.005) and with the fixed scorer: mean 0.8845 vs 0.8872
- **Remove common movement axis**: Built the "remove common movement axis" variant of best.py: after clipping to [-2,2], estimate the top eigenvector v of the training covariance (A = Ztr - Ztr.mean(0), cov = A.T@A/n), then subtract 0.5 * (Ztr@v) outer v from the training rows and the same from the test rows (same v), and hand the result to vote_links(maps=20, size=7, passes=200).

Fixed scorer: mean 0.9187 vs best 0.8872 (+0.0315)
