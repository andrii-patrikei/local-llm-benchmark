# Improvement run muse_glimmer_1_5_30b

20 ideas in 15.9 minutes (75 of the models per hour), 1 agents, ideas by Muse Glimmer 1.5 30B. Start 0.8871, best now 0.8871 (search seeds; this number is optimistic, --final is the honest one). Processor: limit 4.6 GHz, really 2.2 GHz on average, 59 °C on average, 87 °C at most.

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 20 | 18 | 1 | 0 | +0.0003 |
| dice (random settings) | 0 | 0 | 0 | 0 | none |

## Who had the good ideas in this run?

| Team | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| all experts | 15 | 0 | 15 | **0** (0%) | 0 | -1.69 | +0.03 |
| arch | 2 | 0 | 2 | **0** (0%) | 0 | -0.38 | -0.38 |
| bio | 2 | 0 | 2 | **0** (0%) | 0 | -0.22 | +0.03 |
| general | 6 | 0 | 5 | **0** (0%) | 0 | -1.16 | -0.11 |
| lit | 3 | 0 | 3 | **0** (0%) | 0 | -0.39 | +0.00 |
| math | 4 | 0 | 4 | **0** (0%) | 0 | -2.89 | +0.00 |
| phys | 4 | 0 | 4 | **0** (0%) | 0 | -2.84 | -0.03 |

Do not rank yet: one team has only 2 built ideas.

Hit: better than the best method of that moment on the search seeds, and again on up to 20 fresh seeds by more than two standard errors. An idea without any effect passes in 1 of 100 cases. Gains are points on the search seeds. All runs together: experts.md in the results.

| Role | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| arch_engineer | 2 | 0 | 2 | **0** (0%) | 0 | -0.38 | -0.38 |
| bio_neuroscientist | 2 | 0 | 2 | **0** (0%) | 0 | -0.22 | +0.03 |
| general | 6 | 0 | 5 | **0** (0%) | 0 | -1.16 | -0.11 |
| lit_narrators | 2 | 0 | 2 | **0** (0%) | 0 | -0.58 | -0.40 |
| lit_translator | 1 | 0 | 1 | **0** (0%) | 0 | +0.00 | +0.00 |
| math_dynamics | 2 | 0 | 2 | **0** (0%) | 0 | -1.95 | +0.00 |
| math_geometry | 2 | 0 | 2 | **0** (0%) | 0 | -4.77 | -4.77 |
| phys_matter | 2 | 0 | 2 | **0** (0%) | 0 | -5.40 | -0.03 |
| phys_measurement | 2 | 0 | 2 | **0** (0%) | 0 | -0.27 | -0.20 |

Do not rank yet: one role has only 1 built ideas.

| Part | Proposed | Repeats | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|
| distance | 2 | 0 | 2 | **0** (0%) | 0 | -2.39 | +0.00 |
| features | 3 | 0 | 3 | **0** (0%) | 0 | -0.40 | -0.20 |
| groups | 7 | 0 | 6 | **0** (0%) | 0 | -0.15 | +0.00 |
| links | 2 | 0 | 2 | **0** (0%) | 0 | -5.37 | +0.03 |
| placing | 2 | 0 | 2 | **0** (0%) | 0 | -0.26 | -0.17 |
| training | 3 | 0 | 3 | **0** (0%) | 0 | -1.81 | -0.38 |
| voting | 2 | 0 | 2 | **0** (0%) | 0 | -2.26 | -0.40 |

Do not rank yet: one part has only 2 built ideas.

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 105 | Gate links by winner margin | bio_neuroscientist | 1 | +0.0003 | +0.0001 (0.0002) | 2 / 1 | no |
| 106 | Overcluster to eight then merge closest | bio_neuroscientist | 1 | -0.0046 | not run |  | no |
| 107 | Diffuse links across lattice neighbours | phys_matter | 1 | -0.1076 | not run |  | no |
| 108 | One diffusion step before spectral cut | phys_matter | 1 | -0.0003 | not run |  | no |
| 109 | Use classical maps in the vote | general | 1 | -0.0116 | not run |  | no |
| 110 | Assign test rows by nearest training rows | general | 1 | -0.0017 | not run |  | no |
| 111 | Use runner-up node as context | lit_translator | 1 | +0.0000 | +0.0006 (0.0010) | 13 / 12 | no |
| 112 | Diverse map schedules and winners | arch_engineer | 1 | -0.0038 | not run |  | no |
| 113 | Merge by weakest conductance, not closeness | arch_engineer | 0 | dropped by the agent after its own tests | not run |  | no |
| 114 | Capacity-constrained spectral k-means | general | 1 | -0.0011 | not run |  | no |
| 115 | Blend map votes with direct kernel | general | 1 | -0.0411 | not run |  | no |
| 116 | Average snapshots of each map | math_dynamics | 1 | -0.0391 | not run |  | no |
| 117 | Consensus among spectral starts | math_dynamics | 1 | +0.0000 | not run |  | no |
| 118 | Locally scaled winner distances | math_geometry | 1 | -0.0477 | not run |  | no |
| 119 | Merge by bottleneck density | math_geometry | 0 | dropped by the agent after its own tests | not run |  | no |
| 120 | Weight maps by retraining consistency | lit_narrators | 1 | -0.0040 | not run |  | no |
| 121 | Prune highly correlated features | lit_narrators | 1 | -0.0075 | not run |  | no |
| 122 | Kurtosis-weighted feature scaling | phys_measurement | 1 | -0.0020 | not run |  | no |
| 123 | Mahalanobis assignment to spectral clusters | phys_measurement | 1 | -0.0035 | not run |  | no |
| 124 | Weight features by training variance | general | 1 | -0.0026 | not run |  | no |

Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.

- **Gate links by winner margin**: Built margin-gated vote_links exactly as specified: replicated vote_links (maps=20, size=7, passes=200, clip ±2), replacing links() with a gated version keeping a best/second-best pair only when (second-best − best)/second-best > 0.05, preserving C+C.T symmetrisation and the 2.0*bincount diagonal. Single-set check on rqa seed 1 gave 0.803 with 7 groups. Full score: mean 0.8874 vs best 0.8872 (+0.0
- **Overcluster to eight then merge closest**: Built vote_links with final grouping changed to 8 clusters (top_vectors(S,8) + kmeans(unit_rows(U),8)), merging the pair with largest mean S and recomputing 7 centres from unit_rows(U), with test assignment unchanged. Full score: mean 0.8825 vs best 0.8872 (-0.0046), rqa 0.8021 (-0.0087), autocorr 0.9630 (-0.0006). Not a win; no rescue attempted. Likely reason (guess): the extra eigendimension / 8
- **Diffuse links across lattice neighbours**: Built diffuse vote_links: copied vote_links (maps=20, size=7, passes=200, clip ±2) but smoothed each map's C = links + diag(2*bincount) as K @ C @ K, with K = exp(-lattice(size)/1.5) row-normalized, before forming Q; S/T accumulation and spectral/k-means assignment unchanged. Single-seed rqa check: 0.759 vs baseline 0.806. Full scorer (all five sets, seeds 0-2): mean 0.7795 vs best 0.8872 (-0.1076
- **One diffusion step before spectral cut**: Built vote_links with one diffusion step: after accumulating S over 20 maps (size 7, passes 200), replaced S by S_d = P @ S with row-stochastic P = S / row_sums(S), then top_vectors(S_d, 7) and kmeans(unit_rows(U), 7, seed) as before, with test rows projected via the original T formula. Full scorer (3 seeds, all sets): mean 0.8869 vs best 0.8872 (-0.0003); rqa 0.8108 (+0.0000), autocorr 0.9630 (-0
- **Use classical maps in the vote**: Built vote_links with train_map(..., robust=False) only (maps=20, size=7, passes=200, clip at 2 sd unchanged); verified deterministic, 7 groups, runs ~2s. Full scorer: mean 0.8756 vs best 0.8872 (-0.0116), rqa 0.7870 (-0.0237), autocorr 0.9641 (+0.0006). Idea is worse, especially on weak rqa. Most likely reason: guess — Euclidean winner/full pull lets prototypes drift toward extreme rows and the M
- **Assign test rows by nearest training rows**: Built the specified variant: vote_links (20 maps, size 7, passes 200, clip ±2) unchanged for training labels and spectral embedding, but test rows assigned by weighted (exp(-distance)) majority of the 15 nearest training rows in unit_rows(U) space instead of nearest k-means centre. Full scorer (all five sets, seeds 0-2): mean 0.8854 vs best 0.8872 (-0.0017, below the 0.005 noise threshold); rqa 0.
- **Use runner-up node as context**: Built the runner-up-context variant of vote_links (20 maps, size 7, passes 200): each map's similarity contributions used best-best plus 0.5 runner-up-runner-up and 0.25 each best/runner-up cross, keeping S symmetric and the same spectral/k-means step. Full scorer: mean 0.8872, identical to best (rqa 0.8090, -0.0017; autocorr 0.9653, +0.0017). The idea does not win. Likely reason (guess): runner-u
- **Diverse map schedules and winners**: Built diverse vote_links: 20 size-7 maps cycling robust passes 200 alpha (0.05,0.01), robust passes 400 alpha (0.08,0.01), classical passes 200 alpha (0.05,0.01), classical passes 400 alpha (0.08,0.02), accumulating S/T exactly as vote_links with clipping, spectral embedding and final k-means unchanged. Full score: mean 0.8834 vs best 0.8872 (-0.0038, SE 0.0033); rqa 0.8021 (-0.0087), autocorr 0.9
- **Merge by weakest conductance, not closeness**: Built the conductance-merge variant of vote_links (20 maps, size 7, passes 200, clip ±2): top_vectors(S,9), kmeans(unit_rows(U),9), then iteratively merge pairs by conductance = inter-cluster S sum / smaller cluster's S volume, recomputing after each merge, and assigning test rows via the same V embedding against merged centres.

On one seed (rqa, seed 1): merging the lowest-conductance pair gave 
- **Capacity-constrained spectral k-means**: Built capacity-constrained spectral k-means inside vote_links: for each double-sized cluster d in 0..6, k-means++ starts (20), greedy assignment by decreasing nearest/second-nearest margin under caps ceil(2n/7) for d and ceil(n/7) for others, centre recomputation, keeping the lowest within-cluster SSE; test rows assigned by nearest centre as before. Local checks: rqa seed 1 0.7986 vs baseline 0.80
- **Blend map votes with direct kernel**: Built the specified blend: copied vote_links (20 maps, size 7, passes 200, clip ±2), accumulated S/T, then replaced S=0.7S+0.3*exp(-Manhattan dist/median) and T similarly before top_vectors/kmeans/test projection. Full scorer (seeds 0-2, all sets): mean 0.8461 vs best 0.8872 (-0.0411); rqa 0.7766 (-0.0341), autocorr 0.9155 (-0.0480). Clearly worse, so not rescued/tuned. Most likely reason (guess):
- **Average snapshots of each map**: Built the averaged-snapshot variant exactly as specified: each of the 20 size-7 maps in vote_links replaced by the elementwise average of train_map calls at passes 100, 150, and 200 with the same map seed, with winners/links and the vote/spectral grouping unchanged and clipping retained. Full scorer: mean 0.8481 vs best 0.8872 (-0.0391); rqa 0.7344 (-0.0764), autocorr 0.9618 (-0.0017). Clearly wor
- **Consensus among spectral starts**: Built the consensus idea exactly as specified: replicated vote_links (20 maps, size 7, passes 200, clipping), computed S/U, ran kmeans(unit_rows(U), 7, seed+s) for s=0..9, selected the candidate with highest total pairwise co-membership agreement with the other nine, and used its labels/centres unchanged for test projection. Full scorer (seeds 0-2, all five sets): mean 0.8872, rqa 0.8108, autocorr
- **Locally scaled winner distances**: Built vote_links with locally scaled winner distances: each prototype's Manhattan distances were divided by its 5th-nearest training-row distance (floored at 1e-9), best/second-best nodes and the link matrix were taken from the scaled distances, and test rows used the same training-derived scales. Full scorer (all five sets, seeds 0-2): mean 0.8394 vs best 0.8872 (-0.0477); rqa 0.7708 (-0.0399), a
- **Merge by bottleneck density**: Built the specified bottleneck-density variant: replicated vote_links accumulation (20 maps, size 7, passes 200, clip ±2), used top_vectors(S, 12) and kmeans on unit_rows(U) for 12 initial clusters, then repeatedly merged the pair with the largest 25th-percentile of cross-cluster S values until 7 clusters remained, projecting test rows into the same 12-D embedding and translating nearest-centre as
- **Weight maps by retraining consistency**: Built vote_links with maps weighted by squared 200-vs-400-pass retraining consistency (c_i^2 normalized), all other steps unchanged. Full scorer: mean 0.8831 vs best 0.8872 (-0.0041, below the 0.005 threshold), rqa 0.8044 (-0.0064), autocorr 0.9618 (-0.0017). No improvement. Likely reason (guess, untested): raw node-index agreement between 200- and 400-pass maps is a poor stability proxy — many ma
- **Prune highly correlated features**: Built greedy correlation pruning (threshold 0.85, original order, computed from clipped Ztr) before vote_links with maps=20, size=7, passes=200. Full score: mean 0.8796 vs best 0.8872 (-0.0075); rqa 0.7922 (-0.0185), autocorr 0.9670 (+0.0035). The idea is worse overall, driven by rqa. Likely reason (guess): dropping later correlated features removes complementary weak rqa signal rather than pure r
- **Kurtosis-weighted feature scaling**: Built exactly the specified kurtosis-weighted scaling: excess kurtosis of Ztr per feature, w = clip(1 + 0.35*max(kurt,0) - 0.15*max(-kurt,0), 0.7, 1.4), applied to Ztr and Zte then clipped to [-2,2], with vote_links(maps=20, size=7, passes=200) unchanged. Full scorer: mean 0.8851 vs best 0.8872 (-0.0020, within noise); rqa 0.8061 (-0.0046), autocorr 0.9641 (+0.0006). Single-fold check also matched
- **Mahalanobis assignment to spectral clusters**: Built the Mahalanobis variant of best vote_links (maps=20, size=7, passes=200): covariances of unit-row spectral embedding per k-means cluster, regularised by 0.1*(trace/dim)*I, test rows assigned by inverse-covariance distance instead of Euclidean centroid distance. Full scorer: mean 0.8837 vs best 0.8872 (-0.0035), rqa 0.8050 (-0.0058), autocorr 0.9624 (-0.0012). Not a win; single rqa seed 1 was
- **Weight features by training variance**: Built exactly the proposed change: clip Ztr/Zte to [-2,2], compute s=std(Ztr,axis=0), w=clip(s/median(s),0.8,1.25), scale both inputs by w, then call vote_links unchanged (maps=20, size=7, passes=200). Full scorer (seeds 0-2, all five sets): mean 0.8845 vs current best 0.8872, difference -0.0026 (rqa -0.0035, autocorr -0.0017) — below the 0.005 threshold, so no evidence of improvement; 5 children 
