# Improvement run 20261221-204655

3 ideas in 2.0 minutes, 3 agents, ideas by nemochonk, coder, dice. Start 0.8944, best now 0.8944 (search seeds; this number is optimistic, --final is the honest one).

## Were the models better than chance?

| Ideas from | Ideas | Looks | Better on the search seeds | Kept | Best gain on the search seeds |
|---|---|---|---|---|---|
| the models | 2 | 1 | 0 | 0 | -0.0495 |
| dice (random settings) | 1 | 1 | 1 | 0 | +0.0002 |

## Ideas

| # | Idea | By | Looks | Search seeds | Fresh seeds (standard error) | Children better / worse | Kept |
|---|---|---|---|---|---|---|---|
| 17 | vote_links with maps=20, size=8, passes=200, features limited to 3 sd | dice | 1 | +0.0002 | +0.0036 (0.0018) | 29 / 19 | no |
| 18 | Feature subset voting across sets | coder | 1 | -0.0495 | not run |  | no |
| 19 | Pre-rank-transform before clipping | coder | 0 | crashed | not run |  | no |

Fresh seeds are only run for ideas that beat the best on the search seeds. Of the dice, only those are listed.

- **Feature subset voting across sets**: Built feature-subset voting: instead of one 27-feature map ensemble, partitioned the columns into 5 random overlapping subsets of 9 features and trained 6 robust maps (size 8, 100 passes) per subset, pooling the normalized link votes across all 30 maps and reading groups with the same spectral clustering + k-means test embedding as vote_links. Result on 5 seeds: mean accuracy 0.8449 vs 0.8944 for 
- **Pre-rank-transform before clipping**: Built the idea: replaced each feature column of Ztr by its average rank mapped to a uniform [-1,1] distribution, mapped Zte through the training empirical CDF (clamped to [-1,1]), clipped at ±1.5, then ran the current best vote_links (maps=30, size=8, passes=100). Tested with run_python against the clipped baseline on three folds: autocorr seed 1 (0.8889 vs 0.8981), tsfresh seed 1 (0.9514 vs 0.969
