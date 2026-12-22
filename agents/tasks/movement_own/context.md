Experiment: grouping the movement tasks of children without using the labels, from
Patrikei et al. (2026), Acta Gymnica 56, e2026.004.

- 81 children did 7 tasks (4x10 m shuttle run, crawling, cone shuffle run, ring
  collection run, position change drill, gymnastic hoops passing, bench jumping) with a
  motion sensor on the lower back. Crawling was recorded twice, so every child gives 8
  segments. You have 54 children (432 segments); 27 others are kept for a final test.
- Every segment is described by 27 features, in five versions (feature sets): rqa
  (recurrence measures, weak), autocorr, spectr, mix (the three together) and tsfresh.
- EVERY CHILD IS ALREADY COMPARED WITH ITSELF: a value says how many standard deviations a
  segment lies above or below the mean of the same child's own segments. So differences
  between children are gone, and with 8 segments per child no value is larger than 2.5.
- A method gets the features of the training children, cuts them into at most 7 groups
  without seeing a label, and puts the segments of new children into these groups. The
  scorer then names each group after its most frequent task among the training children
  and counts how many new segments get the right task (movement_lab.score).
- The method is not told which segments belong to the same child, and it must not guess it.
  In real use a child may do a task twice or not at all.

The scorer looks at rqa and autocorr first, because the other three sets are nearly
perfect. An idea that wins there is checked again on fresh splits with all five sets.
