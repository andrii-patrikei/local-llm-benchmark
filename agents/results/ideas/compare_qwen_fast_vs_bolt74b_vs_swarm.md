# Idea angles: qwen_fast_20261220_181840, bolt74b_20261220_185030, swarm_20261220_182419

Similarity: embedding; an idea is an own angle if no other run has one closer than 0.8.

| run | ideas | own angles | own and worth testing | worth testing |
|---|---|---|---|---|
| qwen_fast_20261220_181840 | 15 | 4 | 4 | 14 |
| bolt74b_20261220_185030 | 13 | 5 | 5 | 11 |
| swarm_20261220_182419 | 15 | 3 | 1 | 11 |

## Overlap: share of the row's ideas that the column also had

| | qwen_fast_20261220_181840 | bolt74b_20261220_185030 | swarm_20261220_182419 |
|---|---|---|---|
| qwen_fast_20261220_181840 | - | 67% | 40% |
| bolt74b_20261220_185030 | 54% | - | 31% |
| swarm_20261220_182419 | 47% | 53% | - |

## Own angles of qwen_fast_20261220_181840

- **worth testing** (confound hunter who look, nearest 0.744, interest 2): The 5 unused nodes of the 40-node map are not uniformly distributed: they are concentrated at the map's perimeter/corners farthest from the data centroid, so 'nodes used' is mostly a dead-perimeter count and does not measure map quality.
- **worth testing** (curious data scientist, nearest 0.77, interest 2): The 5 unused nodes are not scattered but cluster at the extreme virginica corner: if we relabel the grid nodes by species and check whether unused nodes lie outside the convex hull of used nodes, we can predict that >80% of unused nodes sit at the boundary of the node graph (rows 0 or 7, or cols 0 or 4) AND that those boundary nodes are the ones whose BMU-owning samples are all virginica. In other words, unused nodes are 'dead virginica corners', not random empty cells.
- **worth testing** (confound hunter who look, nearest 0.772, interest 2): The topological errors are not spread randomly across samples: the samples that get wrong 1st/2nd BMU rankings are overwhelmingly versicolor and virginica points sitting in the overlapping region, and the map's versicolor/virginica boundary is locally tangled (2-3 alternating nodes) while the setosa cluster is cleanly ordered.
- **worth testing** (skeptical statistician w, nearest 0.789, interest 1): The 5 unused nodes in the baseline 8x5 map are disproportionately located in the versicolor-virginica boundary zone, meaning the map wastes resolution where species overlap and under-resolves the already-separable setosa region.

## Own angles of bolt74b_20261220_185030

- **worth testing** (confound hunter who look, nearest 0.719, interest 2): The SOM's final weight configuration depends mainly on the order in which the three species first appear in the random sample order, not on the precise random values after that point.
- **worth testing** (skeptical statistician w, nearest 0.747, interest 2): Training on raw (unz-scored) iris data makes sepal length dominate the SOM because its variance is much larger than the other features, so the map separates setosa from the others mainly on sepal length and the topological clustering of the two similar species (versicolor, virginica) degrades. Prediction: on raw data, TE is higher than on z-scored data by at least 0.02 on average across 20 seeds, while purity is unchanged or lower; compare 20 seeds each of train_som(Xz,...) and train_som(X,...) at baseline settings, measuring TE and purity via evaluate(). why: z-scoring is standard, so training on raw data is a cheap, untested perturbation that could reveal feature-scale artefacts in the map.
- **worth testing** (skeptical statistician w, nearest 0.759, interest 2): A PCA initialisation that lies on the first two principal components should make the map more sensitive to the seed because the ordering of the samples determines which PCA directions the nodes capture first, whereas random data-row initialisation averages out the ordering. Prediction: the standard deviation of TE across seeds 0-19 is at least 30% larger for init="pca" than for init="data"; compare 20 seeds of each at baseline settings, measuring TE via evaluate(). why: init="data" is already tested to match init="normal"/"uniform" after 10,000 steps, so PCA is the remaining init that could change seed sensitivity without being a trivial repeat.
- **worth testing** (confound hunter who look, nearest 0.779, interest 2): Because iris is ordered by species, the random sample order (seed-dependent) determines which species' node region forms first and therefore which species gets the corner node on the 8x5 grid. Seed 42 places setosa in a corner (high purity), but other seeds place setosa away from a corner.
- **worth testing** (minimalist who looks for, nearest 0.794, interest 1): Recording the map at a single intermediate step (e.g., step 500) and evaluating it as a final solution yields a different species layout than the fully trained map, because early neighbourhood smoothing preserves global topology that later decay erodes.

## Own angles of swarm_20261220_182419

- **worth testing** (confound hunter who look, nearest 0.783, interest 2): Training for fewer steps (5,000) while maintaining the baseline decay schedules will achieve comparable clustering quality to 10,000 steps for the majority of seeds.
- (minimalist who looks for, nearest 0.778, interest 1): A smaller starting learning rate (alpha=0.1, end=0.01) will stabilize node usage early on, leading to more nodes being utilized than the baseline.
- (confound hunter who look, nearest 0.794, interest 1): A slower initial learning rate (alpha=0.3) compared to the baseline (alpha=0.5) will stabilize the initial mapping without sacrificing overall separation quality.
