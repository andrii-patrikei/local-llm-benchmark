Established findings (Dec 22; dev = these 54 children, locked = the 27 kept apart):
- Comparing every child with itself was the largest step so far. Mean of the five sets on the
  locked children, before and after: the article's map 0.72 and 0.92, vote_links 0.87 and
  0.95, spectral_7 (no map) 0.87 and 0.95.
- Mean and sd of the child's own segments are better than median and MAD, ranks or min-max.
- vote_links now, on dev: rqa 0.80, autocorr 0.96, spectr 0.99, mix 0.99, tsfresh 1.00. A
  linear method that sees the labels gets rqa 0.94 and autocorr 0.97. So the room is in rqa.
- What goes wrong in rqa: crawling (108 segments, the only task that was recorded twice) is
  cut into two groups. So two other tasks have to share one group: cone shuffle run and
  bench jumping. With labels these two can be told apart in 96% of the cases.
- Likeness alone does not repair rqa: cutting 10 to 20 small groups and joining them to 7, by the
  votes or by distance, brings at most 0.3 points. Crawling still has two groups in 15 of 18 folds,
  because its two halves are further apart than cone shuffle run and bench jumping.
- What goes wrong in autocorr: 9% of the shuttle runs and 9% of the bench jumps are mixed up.
- The robust map is no longer better than the classical one, because the outliers came from
  the differences between children.
- Whitening (features without correlations) helps vote_links: +1.6 on dev, +0.8 on locked, nearly all of it
  in rqa. It hurts the classical map, the robust map and spectral_7.
- The best program (whitening, 20 maps of 7 x 7, 200 passes, votes from the links): locked 0.962, with
  labels 0.974. The search ended here.

What the night of Dec 21 tried before children were compared with themselves (389 ideas):
- One clear gain: normal scores (quantiles) of every feature. It is gone with the new scale.
- Small gains of 0.2 to 0.4 points: 200 or 400 passes instead of 100, mixing two grid sizes.
- No clear gain: sharpening, rescaling or thinning out the vote matrix (about 90 ideas), other
  limits for the features (50), more maps, weights for maps or features, random parts of the
  rows or columns for every map, other distances (cosine, Mahalanobis, kernels), more or
  fewer eigenvectors.
