# Checker test: nemo

Checker: `nemochonk` (nemochonk), thinking config, 2026-12-21. Findings hidden from the checker.

| Measure | Result |
|---|---|
| Ideas with a real verdict | 36 |
| Exact verdict right | 9/36 |
| Direction right (supported or partly vs rejected) | 10/36 |
| Baseline: always REJECTED | 23/36 |
| Mean confidence when right / wrong | 0.77 / 0.65 |
| No readable answer | 0 |

## By who proposed the idea

| Proposed by | Ideas | Exact right | Direction right |
|---|---|---|---|
| Bolt 74B | 5 | 2 | 3 |
| Bolt E4B swarm | 7 | 2 | 2 |
| Claude | 4 | 1 | 1 |
| NemoChonk | 8 | 1 | 1 |
| Qwen | 12 | 3 | 3 |

## Per idea

| Real verdict | Predicted | Conf. | By | Hypothesis |
|---|---|---|---|---|
| REJECTED (runs disagreed) | SUPPORTED **x** | 0.58 | Bolt E4B swarm | Increasing the grid dimensions to 10x5 (50 nodes) will lead to better separation between v |
| REJECTED | INCONCLUSIVE **x** | 0.85 | Bolt E4B swarm | Increasing the initial learning rate (alpha start) from 0.5 to 0.7 will increase the mean  |
| PARTLY_SUPPORTED | INCONCLUSIVE **x** | 0.55 | Bolt E4B swarm | A slightly slower initial learning rate (alpha=0.3) compared to the baseline (alpha=0.5) w |
| REJECTED | INCONCLUSIVE **x** | 0.45 | Bolt E4B swarm | The choice of initial weight scaling significantly impacts the final node usage, not just  |
| REJECTED (runs disagreed) | INCONCLUSIVE **x** | 0.55 | Bolt E4B swarm | Changing the initial weight initialization to 'normal' (N(0, 0.05)) will produce a more st |
| SUPPORTED | SUPPORTED | 0.72 | Bolt E4B swarm | A non-standard grid size (e.g., 7x3=21 nodes) will exhibit a higher node utilization (fewe |
| REJECTED | INCONCLUSIVE **x** | 0.55 | Qwen | Nodes used (of 40) correlates negatively with topographic error across seeds: seeds that u |
| REJECTED | REJECTED | 0.62 | Qwen | The 5 unused nodes in the baseline 8x5 map are disproportionately located in the versicolo |
| REJECTED | INCONCLUSIVE **x** | 0.7 | Qwen | Raising the initial neighbourhood radius from 3.0 to 5.0 (sigma=(5.0, 0.5)) while keeping  |
| REJECTED | INCONCLUSIVE **x** | 0.65 | Qwen | The sigma/alpha schedules interact non-additively: raising the final sigma to 1.0 fixes TE |
| PARTLY_SUPPORTED | REJECTED **x** | 0.58 | Qwen | The QE/TE trade-off seen at final sigma 1.0 is not a fundamental trade-off but a symptom o |
| REJECTED | INCONCLUSIVE **x** | 0.58 | Qwen | A higher final sigma (1.5 instead of 0.5) produces a purity gain on versicolor and virgini |
| REJECTED | REJECTED | 0.85 | Bolt 74B | A PCA initialisation that lies on the first two principal components should make the map m |
| SUPPORTED | SUPPORTED | 0.72 | Bolt E4B swarm | Training for fewer steps (5,000) while maintaining the baseline decay schedules will achie |
| REJECTED | INCONCLUSIVE **x** | 0.65 | Qwen | The 5 unused nodes are not scattered but cluster at the extreme virginica corner: if we re |
| REJECTED | INCONCLUSIVE **x** | 0.6 | Bolt 74B | Training on raw (unz-scored) iris data makes sepal length dominate the SOM because its var |
| PARTLY_SUPPORTED | PARTLY_SUPPORTED | 0.65 | Qwen | The topological errors are not spread randomly across samples: the samples that get wrong  |
| REJECTED | INCONCLUSIVE **x** | 0.6 | Bolt 74B | Because iris is ordered by species, the random sample order (seed-dependent) determines wh |
| REJECTED | SUPPORTED **x** | 0.72 | Qwen | The 5 unused nodes of the 40-node map are not uniformly distributed: they are concentrated |
| REJECTED | REJECTED | 0.99 | Bolt 74B | The SOM's final weight configuration depends mainly on the order in which the three specie |
| PARTLY_SUPPORTED | SUPPORTED **x** | 0.8 | Bolt 74B | Recording the map at a single intermediate step (e.g., step 500) and evaluating it as a fi |
| REJECTED | PARTLY_SUPPORTED **x** | 0.55 | NemoChonk | The quantisation error will show strong diminishing returns: most of the improvement avail |
| REJECTED | SUPPORTED **x** | 0.55 | NemoChonk | A wider starting neighbourhood may preserve the observed low TE while causing an unnoticed |
| PARTLY_SUPPORTED | INCONCLUSIVE **x** | 0.65 | NemoChonk | Late QE gains can be obtained simply by keeping BMU updates active, rather than by widenin |
| SUPPORTED | SUPPORTED | 0.88 | NemoChonk | The remaining classification errors are mostly a single versicolor/virginica boundary prob |
| REJECTED | INCONCLUSIVE **x** | 0.65 | Qwen | There is a critical period for map plasticity in the SOM: if the map is trained normally f |
| PARTLY_SUPPORTED | REJECTED **x** | 0.8 | NemoChonk | Setosa deprivation has a critical-period effect: removing setosa from the outset prevents  |
| REJECTED | INCONCLUSIVE **x** | 0.9 | Qwen | The stationary jitter of the weight cloud is governed by the ratio of final alpha to the s |
| REJECTED | INCONCLUSIVE **x** | 0.6 | NemoChonk | After training, constant-parameter SOMs retain a stationary fluctuation cloud rather than  |
| REJECTED | REJECTED | 0.72 | Qwen | As sigma decreases, the SOM undergoes a sharp topology-locking transition: above the trans |
| PARTLY_SUPPORTED | INCONCLUSIVE **x** | 0.65 | NemoChonk | Finished iris maps from different seeds are predominantly copies of one ordering, up to gr |
| PARTLY_SUPPORTED | INCONCLUSIVE **x** | 0.7 | NemoChonk | In the high-dimensional stationary regime, node allocation approximately follows the class |
| REJECTED | REJECTED | 0.78 | Claude | On a finished iris map, how fast it can still change after setosa disappears depends only  |
| PARTLY_SUPPORTED | REJECTED **x** | 0.62 | Claude | On a finished iris map, how fast it can still change after setosa disappears depends only  |
| REJECTED | PARTLY_SUPPORTED **x** | 0.55 | Claude | The pull at which a finished map stops giving up a removed class's nodes does not depend o |
| PARTLY_SUPPORTED (runs disagreed) | INCONCLUSIVE **x** | 0.85 | Claude | What decides whether a finished map gives up a removed class's nodes is the total pull ove |
