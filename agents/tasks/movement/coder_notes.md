- Baseline check: movement_lab.score(movement_lab.robust_map, seeds=(1,)) runs in a few
  seconds and must give a mean between 0.79 and 0.83.
- score() already uses all processes this script may use. Times for one seed on all five
  sets: robust_map and robust_links about 3 s, vote_links 7 s, kmeans_7 and spectral_7 1 s.
  Five seeds of two methods take about 30 s. A script has a time limit, so split long
  comparisons over several scripts, or say why you used fewer sets or seeds.
- The rows of the data lie in task order (every child: tasks 1 to 7, then crawling again).
  Never let a method use row numbers.
- Never use y inside a method. Use it only to look at mistakes afterwards.
- For a claim about "accuracy" use the mean over the five sets unless it names a set.
- Compare methods on the same seeds and report the difference per seed.
