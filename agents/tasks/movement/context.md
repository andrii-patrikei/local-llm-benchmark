Experiment: grouping the movement tasks of children without using the labels, from
Patrikei et al. (2026), Acta Gymnica 56, e2026.004.

- 81 children did 7 tasks (4x10 m shuttle run, crawling, cone shuffle run, ring
  collection run, position change drill, gymnastic hoops passing, bench jumping) with a
  motion sensor on the lower back. Crawling was recorded twice, so every child gives 8
  segments. You have 54 children (432 segments); 27 others are kept for a final test.
- Every segment is described by 27 features, in five versions (feature sets): rqa
  (recurrence measures, weak), autocorr, spectr, mix (the three together) and tsfresh.
  The features are heavy-tailed: single values lie up to 16 sd from the mean.
- A method gets the features of the training children, cuts them into at most 7 groups
  without seeing a label, and puts the segments of new children into these groups. The
  scorer then names each group after its most frequent task among the training children
  and counts how many new segments get the right task (movement_lab.score).

Published methods: the article's classical 5x5 map with k-medoids on the 25 prototypes
(classical_map), and a robust map with a Manhattan winner and a clipped pull (robust_map).

The mean over the five sets moves by about 0.005 to 0.012 (sd) from seed to seed. Compare
methods on the same seeds, and use 5 or more.
