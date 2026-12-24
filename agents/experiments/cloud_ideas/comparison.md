# Local and cloud models next to each other

Written by `compare.py` from the history files of the loop, the same counting for all. The story behind it: [report.md](report.md).

## Having ideas

| | Ideas | Never got a score | Changed almost nothing | Clearly worse | Real gains | Kept | Largest gain | "Guess" about the reason |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B, PC | 90 | 20 | 36% | 27% | 2 | 2 | +1.55 | 77 of 90 |
| Muse Glimmer 1.5 30B, PC | 20 | 2 | 22% | 33% | 0 | 0 | none | 20 of 20 |
| Qwen4-35B-A3B, thinking, PC | 20 | 2 | 39% | 33% | 1 | 1 | +0.81 | 15 of 20 |
| Haiku 5.5 | 20 | 0 | 45% | 15% | 0 | 0 | none | 20 of 20 |
| Sonnet 5.6 | 20 | 0 | 15% | 35% | 2 | 0 | +0.24 | 20 of 20 |
| Opus 5.6 | 8 | 0 | 12% | 0% | 5 | 4 | +1.19 | 2 of 8 |
| NemoChonk 95B, laptop, first night* | 60 | 10 | 26% | 32% | 0 | 0 | none | 47 of 60 |
| Qwen4-35B-A3B, PC, first night* | 331 | 68 | 32% | 29% | 8 | 1 | +0.95 | 217 of 331 |

\* The first night, before every child was compared with itself. Another start and other seeds, so only a rough comparison.

Almost nothing: at most 0.1 points on the search seeds. Clearly worse: 0.5 points or more. Real gain: better on the search seeds and again on fresh seeds by more than two standard errors. Never got a score: dropped by the builder after its own tests, or crashed.

Qwen also wrote 31 ideas in this block (31 of 124) that were earlier ones in other words. The loop did not build them. In the cloud runs nobody checked this. Qwen wrote the ideas of this block without thinking first, because that saves time. The cloud models could think.

## Building ideas

Gain in points on fresh seeds against the method that Opus had at that moment (54 children, five feature sets). "kept": more than three standard errors. "not better": already worse on the search seeds.

| Idea | built by Opus | built by Sonnet | built by Haiku | built by Qwen on the PC |
|---|---|---|---|---|
| Cut fourteen groups, then merge to seven | +1.19 kept | +0.49 kept | +0.49 kept | +0.49 kept, not better, nothing that runs |
| Replay the groups into a linear discriminant | +0.88 | +0.90 kept | +0.90 kept | +0.90 kept, +0.90 kept, +0.90 kept |
| Second round of maps in fluctuation units | +0.76 kept | +0.64 | +0.62 | +0.03, +0.53, +0.53 |
| Many cuts at several scales vote | +0.25 kept | +0.19 kept | +0.18 kept | +0.17 kept, +0.23 kept, +0.32 kept |
| Together, mean of the tries | +3.1 | +2.2 | +2.2 | +1.7 |
| Together, the try with the best search score | | | | +2.2 |

Qwen: 7 of 12 tries kept, 9 better by more than two standard errors, 6 minutes and 14,935 tokens per try.


## The same prompts, all models

Two ideas per prompt. In brackets the change on the search seeds in points, bold: a real gain. All start from the same method. From the second prompt on every model also sees its own results so far.

| Role in the prompt | Qwen4-35B-A3B | Muse Glimmer 1.5 30B | Qwen4-35B-A3B, thinking | Haiku 5.5 | Sonnet 5.6 | Opus 5.6 |
|---|---|---|---|---|---|---|
| bio_neuroscientist | Normalize node occupancy before building votes (no score)<br>Drop maps with too-spread winner distribution (+0.00) | Gate links by winner margin (+0.03)<br>Overcluster to eight then merge closest (-0.46) | Prune duplicate map territories (-5.24)<br>Cap segment total drive (no score) | Fatigue on frequent winners during map training (-0.49)<br>Count links only for near second-best nodes (-0.09) | Slow linear learner consolidates the fast groups (-0.09)<br>Many small groups first, then join by co-activity (-1.48) | Cut fourteen groups, then merge to seven (**+4.08**)<br>Replay the groups into a linear discriminant (**+2.40**) |
| phys_matter | Diffuse vote matrix before spectral cut (-3.47)<br>Longer maps with decaying learning rate (-0.69) | Diffuse links across lattice neighbours (-10.76)<br>One diffusion step before spectral cut (-0.03) | Stiff sheet for vote maps (-1.16)<br>Diffuse features before voting (-2.66) | Momentum in map training to pass small bumps (-0.26)<br>Diffusion-time weighting of the spectral embedding (-0.26) | One diffusion step toward nearest training segments (-0.20)<br>Elastic map relaxing from stiff to soft (-10.97) | Second round of maps in fluctuation units (**+2.08**)<br>Many cuts at several scales vote (**+0.35**) |
| general | Size-corrected spectral cut on vote matrix (no score)<br>Weight maps by link-matrix consistency (+0.03) | Use classical maps in the vote (-1.16)<br>Assign test rows by nearest training rows (-0.17) | Merge split crawling by coherence (-5.06)<br>Assign test by vote mass (+0.09) | Place test rows by vote of nearest training rows in the embedding (-0.06)<br>Smooth the link matrix over grid neighbours (+0.09) | Weight features by how well groups explain them (-0.58)<br>Balanced-size spectral k-means on the vote matrix (-0.06) | Every group gets its own width (**+0.90**)<br>Every map of round two has own units (-0.06) |
| lit_translator | Per-feature scaling by within-child variance (-0.26)<br>Merge crawling via mutual nearest neighbors (-12.50) | Use runner-up node as context (+0.00) | Vote over two map accents (-0.61)<br>Fine groups merged by vote (-0.49) | Fit group centres only on segments both halves agree on (-0.03)<br>Place test rows by mean link affinity per group (+0.09) | Half the maps read softly whitened features (**+0.61**)<br>Add a shared-neighbour witness to the vote matrix (-0.32) | Two translators teach each other (-0.17)<br>Squares unmask tasks with the same mean (+0.23) |
| arch_engineer | Alternate Manhattan and Euclidean distances across maps (-0.55)<br>Boost weakest inter-node links before spectral cut (+0.03) | Diverse map schedules and winners (-0.38)<br>Merge by weakest conductance, not closeness (no score) | Weight modes by eigenvalue (+0.00)<br>Covered prototype start (-0.38) | Refit k-means centres on the strongest rows only (-0.03)<br>Tie empty map nodes to their nearest used node (+0.00) | Close the weakest cut, open the weakest group (+0.20)<br>Soft winners give each vote some tolerance (-0.32) |  |
| general | Cut 6, split the tightest group (-11.17)<br>Split-tie refinement of final groups (no score) | Capacity-constrained spectral k-means (-0.11)<br>Blend map votes with direct kernel (-4.11) | Soft node votes (no score)<br>Conservative neighbor relabeling (+0.03) | Square the co-association matrix before the eigen step (-0.09)<br>Average-linkage merge instead of k-means on the embedding (-0.38) | Shrink the noise directions seen between near neighbours (**+0.70**)<br>Symmetric non-negative factorisation replaces the k-means cut (-0.11) |  |
| math_dynamics | Average prototypes over last third of passes (no score)<br>Use element-wise median across map vote matrices (+0.06) | Average snapshots of each map (-3.91)<br>Consensus among spectral starts (+0.00) | Cloud-averaged node votes (+0.00)<br>Consensus k-means partition (-1.76) | Average each map's prototypes over its last passes (+0.12)<br>Blend the map co-association with raw feature closeness (-3.47) | Let every map come to rest at its mean (-0.14)<br>Each map decides its groups, then maps vote (-0.09) |  |
| math_geometry | Density-aware mutual-kNN pre-cut (-5.99)<br>Shared-neighbour Jaccard on vote matrix (no score) | Locally scaled winner distances (-4.77)<br>Merge by bottleneck density (no score) | Local majority for test rows (-0.06)<br>Require common-neighbor support (-0.35) | Smooth the spectral rows over mutual neighbours first (+0.12)<br>Place test rows by distance relative to group spread (-0.69) | Maps learn only from the dense core (-1.16)<br>Place new segments by locally scaled neighbours (-0.20) |  |
| lit_narrators | Rank maps by cross-map agreement, keep top half (-0.03)<br>Add second-best node votes to link matrix (+0.03) | Weight maps by retraining consistency (-0.40)<br>Prune highly correlated features (-0.75) | Add third and fourth witnesses (-0.03)<br>Trim map-specific outliers (+0.09) | Drop one feature from each highly correlated pair (-0.32)<br>Shared-neighbour similarity for the co-association matrix (-0.29) | Maps read sparse rows more often than repeated ones (-0.43)<br>Cap each feature's voice when choosing nodes (-1.07) |  |
| phys_measurement | Subtract common-mode baseline from vote matrix (-0.26)<br>Precision-weighted group count by eigengap (-1.71) | Kurtosis-weighted feature scaling (-0.20)<br>Mahalanobis assignment to spectral clusters (-0.35) | Margin-calibrated links (-0.26)<br>Remove common movement axis (**+3.15**) | Keep extreme training rows out of map training only (+0.00)<br>Keep only the strong principal directions of features (-5.24) | Gain per feature from leave-one-out twin noise (-2.78)<br>Half the votes from a second kind of map (-1.01) |  |
