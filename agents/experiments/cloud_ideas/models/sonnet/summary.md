# Improvement run sonnet

20 ideas in 61.3 minutes (20 of the models per hour), 1 agents, ideas by Claude Sonnet 5.6. Start 0.8871, best now 0.8871 (search seeds; this number is optimistic, --final is the honest one). Two processor cores in the cloud, shared by all models, so the minutes say little.

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 20 | 20 | 3 | 0 | +0.0070 |
| dice (random settings) | 0 | 0 | 0 | 0 | none |

## Who had the good ideas in this run?

| Team | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| general | 4 | 0 | 0 | 4 | **1** (25%) | 0 | -0.01 | +0.70 |
| lit | 4 | 0 | 0 | 4 | **1** (25%) | 0 | -0.30 | +0.61 |
| all experts | 16 | 0 | 0 | 16 | **1** (6%) | 0 | -1.21 | +0.61 |
| arch | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.06 | +0.20 |
| bio | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.78 | -0.09 |
| math | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -0.40 | -0.09 |
| phys | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -3.74 | -0.20 |

Do not rank yet: one team has only 2 built ideas.

Hit: better than the best method of that moment on the search seeds, and again on up to 20 fresh seeds by more than two standard errors. An idea without any effect passes in 1 of 100 cases. Gains are points on the search seeds. All runs together: experts.md in the results.

| Role | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| lit_translator | 2 | 0 | 0 | 2 | **1** (50%) | 0 | +0.15 | +0.61 |
| general | 4 | 0 | 0 | 4 | **1** (25%) | 0 | -0.01 | +0.70 |
| arch_engineer | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.06 | +0.20 |
| bio_neuroscientist | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.78 | -0.09 |
| lit_narrators | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.75 | -0.43 |
| math_dynamics | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.12 | -0.09 |
| math_geometry | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.68 | -0.20 |
| phys_matter | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -5.58 | -0.20 |
| phys_measurement | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -1.89 | -1.01 |

Do not rank yet: one role has only 2 built ideas.

| Part | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| distance | 2 | 0 | 0 | 2 | **1** (50%) | 0 | -0.19 | +0.70 |
| voting | 4 | 0 | 0 | 4 | **1** (25%) | 0 | -0.20 | +0.61 |
| features | 3 | 0 | 0 | 3 | **0** (0%) | 0 | -1.19 | -0.20 |
| groups | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -0.36 | +0.20 |
| links | 1 | 0 | 0 | 1 | **0** (0%) | 0 | -0.32 | -0.32 |
| placing | 2 | 0 | 0 | 2 | **0** (0%) | 0 | -0.14 | -0.09 |
| training | 4 | 0 | 0 | 4 | **0** (0%) | 0 | -3.18 | -0.14 |

Do not rank yet: one part has only 1 built ideas.

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 105 | Slow linear learner consolidates the fast groups | bio_neuroscientist | 1 | -0.0009 | not run |  | no |
| 106 | Many small groups first, then join by co-activity | bio_neuroscientist | 1 | -0.0148 | not run |  | no |
| 107 | One diffusion step toward nearest training segments | phys_matter | 1 | -0.0020 | not run |  | no |
| 108 | Elastic map relaxing from stiff to soft | phys_matter | 1 | -0.1097 | not run |  | no |
| 109 | Weight features by how well groups explain them | general | 1 | -0.0058 | not run |  | no |
| 110 | Balanced-size spectral k-means on the vote matrix | general | 1 | -0.0006 | not run |  | no |
| 111 | Half the maps read softly whitened features | lit_translator | 1 | +0.0061 | +0.0024 (0.0012) | 29 / 15 | no |
| 112 | Add a shared-neighbour witness to the vote matrix | lit_translator | 1 | -0.0032 | not run |  | no |
| 113 | Close the weakest cut, open the weakest group | arch_engineer | 1 | +0.0020 | +0.0002 (0.0004) | 25 / 15 | no |
| 114 | Soft winners give each vote some tolerance | arch_engineer | 1 | -0.0032 | not run |  | no |
| 115 | Shrink the noise directions seen between near neighbours | general | 1 | +0.0070 | +0.0024 (0.0008) | 29 / 7 | no |
| 116 | Symmetric non-negative factorisation replaces the k-means cut | general | 1 | -0.0011 | not run |  | no |
| 117 | Let every map come to rest at its mean | math_dynamics | 1 | -0.0014 | not run |  | no |
| 118 | Each map decides its groups, then maps vote | math_dynamics | 1 | -0.0009 | not run |  | no |
| 119 | Maps learn only from the dense core | math_geometry | 1 | -0.0116 | not run |  | no |
| 120 | Place new segments by locally scaled neighbours | math_geometry | 1 | -0.0020 | not run |  | no |
| 121 | Maps read sparse rows more often than repeated ones | lit_narrators | 1 | -0.0043 | not run |  | no |
| 122 | Cap each feature's voice when choosing nodes | lit_narrators | 1 | -0.0107 | not run |  | no |
| 123 | Gain per feature from leave-one-out twin noise | phys_measurement | 1 | -0.0278 | not run |  | no |
| 124 | Half the votes from a second kind of map | phys_measurement | 1 | -0.0101 | not run |  | no |

Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.

- **Slow linear learner consolidates the fast groups**: Built: ridge (penalty 10) replay of vote_links groups, 10 rounds, final linear model places train and test. Score: mean -0.0009 (rqa +0.018, autocorr -0.020), no gain. Guess: linear rule cleans the noisy rqa groups but moves good autocorr borders towards a linear cut.
- **Many small groups first, then join by co-activity**: Built: 14 spectral clusters of the vote matrix, joined to 7 by highest normalised mean co-activity. Score: clearly worse, mean -0.0148 (rqa -0.017, autocorr -0.012). Guess: greedy joining builds uneven groups (some very small, some large), so tasks still merge.
- **One diffusion step toward nearest training segments**: Built: one half-weight diffusion step to 10 nearest training rows for train and test, then vote_links. Score: mean -0.0020 (rqa -0.011, autocorr +0.007), no clear change. Guess: smoothing sharpens clean autocorr clusters but in rqa neighbours often belong to another task, so borders blur.
- **Elastic map relaxing from stiff to soft**: Built: elastic map (60 batch rounds, lam 10 to 0.3) in place of the online map inside vote_links. Score: much worse, mean -0.110 (rqa -0.093, autocorr -0.127). Guess: stiffness stays too high, nodes bunch in the middle and one huge group forms with a few tiny ones.
- **Weight features by how well groups explain them**: Ran vote_links, weighted each clipped feature by eta2 of the training groups (divided by max), ran vote_links again. Score -0.0058 (se 0.0023): rqa -0.010, autocorr -0.002; children 9 better, 19 worse. Guess: the weights reinforce whatever the first grouping already did, including the crawling split, so they cannot help separate the merged tasks.
- **Balanced-size spectral k-means on the vote matrix**: Size-penalised k-means on the vote embedding (lam 1.0, since 0.3 changed almost nothing). Score -0.0006 (se 0.0016): rqa +0.001, autocorr -0.002, no effect. Guess: the embedding clusters are compact and far apart, so a size penalty moves only a few border rows and does not undo the crawling split.
- **Half the maps read softly whitened features**: Ten of the 20 maps read a softly whitened copy (eigenvalue+0.05 mean)^-0.25 of the clipped features, all vote into one S/T. Score +0.0061 (se 0.0037): rqa +0.001, autocorr +0.012, children 21 better, 12 worse. Guess: correlated features were counted repeatedly; the second view lowers their weight and helps separate shuttle run from bench jumping in autocorr, while rqa is unchanged.
- **Add a shared-neighbour witness to the vote matrix**: Added a shared-20-nearest-neighbour similarity (scaled by its mean) to the vote matrix. Score -0.0032 (se 0.0033): rqa -0.008, autocorr +0.002, no gain. Guess: in rqa the raw neighbourhoods mix tasks more than the map votes do, so the extra witness is not independent enough and adds noise.
- **Close the weakest cut, open the weakest group**: Built as specified: merge the pair of groups with the highest normalised co-activity, split the group (of 6, the merged one included) with the smallest normalised cut, place test rows by mean vote. Score +0.0020 (se 0.0018): rqa +0.005, autocorr -0.001, no clear gain. Tested on rqa seed 1: in 8 of 9 folds the group chosen for splitting was the merged one itself, so the step mostly just redraws the
- **Soft winners give each vote some tolerance**: Built soft memberships p=exp(-(d-dmin)/tau), tau=0.15 mean best distance, used for C diagonal, S and T. Score -0.0032 (se 0.0019): rqa -0.009, autocorr +0.002, no gain, slightly worse. Memberships spread over about 1.6 nodes. Guess: rqa borderline segments lie between tasks, so grading their votes blurs the groups further; the 20 maps already average out hard-winner noise.
- **Shrink the noise directions seen between near neighbours**: Built: covariance of differences to 5 nearest training rows, scaled to mean diagonal 1, shrunk 0.5 to identity, inverse square root applied to train and test before vote_links. Score +0.0069 (se 0.0029): rqa +0.004, autocorr +0.010; 16 children better, 6 worse. Guess: directions where near-identical segments still differ are correlated nuisance features; damping them mostly helps separate tasks in
- **Symmetric non-negative factorisation replaces the k-means cut**: Built as specified: symmetric NMF of the normalised vote matrix started from the k-means labels, test rows by mean vote. Score -0.0012 (se 0.0012): no effect (rqa -0.002, autocorr -0.001). Tested on rqa seed 1: only 0 to 8 of about 384 training rows change group per fold. Guess: the k-means cut is already a fixed point of the factorisation, so the limit is in the vote matrix, not in how it is cut.
- **Let every map come to rest at its mean**: Built the idea as written: after each of the 20 maps, 20 noise-free settling steps (node's own rows, half step, clipped pull) before winners and links. Score: mean -0.0014 (se 0.0013), rqa -0.001, autocorr -0.002; no gain. Guess: the last-step jitter is small compared with the differences between maps, and the 20-map vote already averages it out.
- **Each map decides its groups, then maps vote**: Built as written: each of the 20 maps cuts its own similarity into 7 groups; co-membership votes replace S and T; final cut unchanged. Score: mean -0.0009 (se 0.0015), rqa -0.005, autocorr +0.004; no gain. Guess: most maps make the same crawling split, so hard votes do not outvote it, and in rqa hard decisions lose the graded information.
- **Maps learn only from the dense core**: Built: maps trained and links counted on the 80% densest training rows (10th neighbour distance), all rows still get winners and votes. Score: mean -0.0116 (se 0.0051), rqa -0.024, autocorr +0.001; worse. Guess: in rqa the sparse rows are whole parts of some tasks, not bridges, so dropping them gives those tasks too few nodes.
- **Place new segments by locally scaled neighbours**: Built as written: training groups unchanged, test rows placed by a weighted vote of 15 locally scaled nearest training rows. Score: mean -0.0020 (se 0.0030), rqa -0.006, autocorr +0.002; no gain. Guess: the raw neighbourhoods in rqa mix tasks more than the 20-map vote does, and errors come from the training groups more than from placing.
- **Maps read sparse rows more often than repeated ones**: Built: in vote_links (20 maps, 7x7, 200 passes, 2 sd clip) each map trains on a bootstrap of training rows drawn with probability proportional to the distance to the 10th neighbour; winners, links and cut use all rows. Score: mean -0.0043 (se 0.0026), rqa -0.009, autocorr +0.001; no gain, slightly worse in rqa. Guess: crawling is not denser than the other tasks in feature space, so sparse sampling
- **Cap each feature's voice when choosing nodes**: Built: in vote_links each feature difference is capped at 1 when picking best and second-best nodes (training unchanged). Score: mean -0.0107 (se 0.0036), rqa -0.012, autocorr -0.010; clearly worse. Guess: large single-feature differences carry real task information, and after the 2 sd clip nothing wild is left to suppress.
- **Gain per feature from leave-one-out twin noise**: Built: per-feature gain clip(sqrt(median m / m_j), 0.5, 2) from the 5 neighbours found on the other 26 features, applied after the 2 sd clip, then vote_links unchanged. Score: mean -0.0278 (se 0.0057), rqa -0.042, autocorr -0.014; clearly worse. Guess: predictability by other features measures redundancy more than task signal, so correlated (e.g. crawling-splitting) features are amplified and inde
- **Half the votes from a second kind of map**: Built: in vote_links the odd-numbered of 20 maps are classical (robust=False) with Euclidean winners and links, even maps unchanged. Score: mean -0.0101 (se 0.0030), rqa -0.023, autocorr +0.003; worse, due to rqa. Guess: the classical maps are clearly weaker on rqa, so their votes add their own errors more than they cancel those of the robust maps.
