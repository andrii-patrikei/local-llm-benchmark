# Improvement run opus

8 ideas in 178.5 minutes (3 of the models per hour), 1 agents, ideas by Claude Opus 5.6. Start 0.8871, best now 0.9612 (search seeds; this number is optimistic, --final is the honest one). Two processor cores in the cloud, shared by all models, so the minutes say little.

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 8 | 8 | 6 | 4 | +0.0408 |
| dice (random settings) | 0 | 0 | 0 | 0 | none |

## Who had the good ideas in this run?

| Team | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| bio | 2 | 0 | 0 | 2 | **2** (100%) | 1 | +3.24 | +4.08 |
| phys | 2 | 0 | 0 | 2 | **2** (100%) | 2 | +1.22 | +2.08 |
| all experts | 6 | 0 | 0 | 6 | **4** (67%) | 3 | +1.49 | +4.08 |
| general | 2 | 0 | 0 | 2 | **1** (50%) | 1 | +0.42 | +0.90 |
| lit | 2 | 0 | 0 | 2 | **0** (0%) | 0 | +0.03 | +0.23 |

Do not rank yet: one team has only 2 built ideas.

Hit: better than the best method of that moment on the search seeds, and again on up to 20 fresh seeds by more than two standard errors. An idea without any effect passes in 1 of 100 cases. Gains are points on the search seeds. All runs together: experts.md in the results.

| Role | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| bio_neuroscientist | 2 | 0 | 0 | 2 | **2** (100%) | 1 | +3.24 | +4.08 |
| phys_matter | 2 | 0 | 0 | 2 | **2** (100%) | 2 | +1.22 | +2.08 |
| general | 2 | 0 | 0 | 2 | **1** (50%) | 1 | +0.42 | +0.90 |
| lit_translator | 2 | 0 | 0 | 2 | **0** (0%) | 0 | +0.03 | +0.23 |

Do not rank yet: one role has only 2 built ideas.

| Part | Proposed | Repeats | Judged bad | Built | Hits | Kept | Mean gain | Best gain |
|---|---|---|---|---|---|---|---|---|
| groups | 1 | 0 | 0 | 1 | **1** (100%) | 1 | +4.08 | +4.08 |
| placing | 2 | 0 | 0 | 2 | **2** (100%) | 1 | +1.65 | +2.40 |
| distance | 2 | 0 | 0 | 2 | **1** (50%) | 1 | +1.01 | +2.08 |
| voting | 2 | 0 | 0 | 2 | **1** (50%) | 1 | +0.09 | +0.35 |
| features | 1 | 0 | 0 | 1 | **0** (0%) | 0 | +0.23 | +0.23 |

Do not rank yet: one part has only 1 built ideas.

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 105 | Cut fourteen groups, then merge to seven | bio_neuroscientist | 1 | +0.0408 | +0.0118 (0.0019) | 45 / 7 | **yes** |
| 106 | Replay the groups into a linear discriminant | bio_neuroscientist | 1 | +0.0240 | +0.0088 (0.0033) | 40 / 11 | no |
| 107 | Second round of maps in fluctuation units | phys_matter | 1 | +0.0208 | +0.0076 (0.0022) | 33 / 16 | **yes** |
| 108 | Many cuts at several scales vote | phys_matter | 1 | +0.0035 | +0.0025 (0.0006) | 23 / 4 | **yes** |
| 109 | Every group gets its own width | general | 1 | +0.0090 | +0.0058 (0.0015) | 24 / 4 | **yes** |
| 110 | Every map of round two has own units | general | 1 | -0.0006 | not run |  | no |
| 111 | Two translators teach each other | lit_translator | 1 | -0.0017 | not run |  | no |
| 112 | Squares unmask tasks with the same mean | lit_translator | 1 | +0.0023 | +0.0020 (0.0012) | 18 / 10 | no |

Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.

- **Cut fourteen groups, then merge to seven**: Built: the votes of the 20 maps are unchanged; the cut now makes 28 small groups (k-means in the space of the 20 leading vectors) and then joins the cheapest pair again and again until 7 are left. Cost of a merge = Ward cost in units of the pooled scatter inside the current groups (10% ridge). The part of the idea that uses the scatter of the pair itself was dropped: the more weight the common sca
- **Replay the groups into a linear discriminant**: Built: the merged groups of the training rows teach a linear discriminant with one common covariance; it regroups the training rows and learns again, up to 20 rounds or until nothing changes, and it alone places the new rows. The ridge is 1% of the mean diagonal instead of 10%: between 0.1% and 3% the result is the same (0.948 to 0.951 on five seeds that the scorer does not use), 10% and more is a
- **Second round of maps in fluctuation units**: Built: round one is the method as it was. The scatter inside its 7 groups gives the units for 20 more maps: 10 see all directions, each divided by its own fluctuation, 10 see only the directions in which the groups differ (weight sqrt(1 - 1/r)). Their votes are added to those of the first round, then cut and merge as before. Changes against the text: units from 7 groups instead of 12, and both kin
- **Many cuts at several scales vote**: Built: cut and merge are repeated 28 times on the same votes, with 16 to 40 small groups and 3 starts of k-means each; the run that agrees best with all others names the groups, then the majority decides for training rows and new rows. Score: mean 0.952 against 0.949 (+0.0035, standard error 0.0013), rqa +0.005, autocorr +0.002; on three seeds that the scorer does not use +0.001. So the gain is sm
- **Every group gets its own width**: Built: the voted groups are only the start of a Gaussian mixture in all 27 directions. Every group has its own share, mean and scatter (one quarter own, three quarters common scatter, chosen on seeds 3 to 5 where half own was too noisy for 27 directions in rqa), 15 rounds with soft probabilities; a training row is judged without itself (closed formula), new rows go to the group with the largest sh
- **Every map of round two has own units**: Built as written: ten cuts of the first votes (16 to 40 small groups, three starts of k-means each), ten sets of units, map i of the second round and its weighted twin learn in the units of cut i; the rest is the current best. Score: 0.9606 against 0.9612, -0.0006 (children better / worse 1 / 3), rqa -0.0006, autocorr -0.0006. So no gain, no loss. Reason (tested on seeds 3 to 5): the starting grou
- **Two translators teach each other**: Built as written: after the vote of the cuts the mixture (own scatter 0.25) and a kernel rule (ridge regression of the group memberships, h 1, ridge 0.3, leave-one-out) learn together for at most 12 rounds, only rows with the same name from both teach, and the sum of both votes decides. Score: 0.9595 against 0.9612, -0.0017 (standard error 0.0009, children better / worse 1 / 6), rqa -0.0029, autoc
- **Squares unmask tasks with the same mean**: Built: values and half their squares (54 columns), but only for placing the new rows. The mixture on the 27 values learns the groups as before; then a second rule of the same kind (own share 0.1, a ridge of 0.1 of the mean variance, values without the limit of 2 sd) learns from the final probabilities of the training rows, and a new row goes to the group with the largest sum of both log densities.
