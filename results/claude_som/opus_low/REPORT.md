# SOM on iris: report
Environment: Python 3.13.18, NumPy 2.5.3, matplotlib 3.11.2 (plotly 7.2.0). Nothing missing, nothing installed.
Files (./opus_low): som.py, iris.csv (from R write.csv), node_assignments.csv, som_weights.csv, som_plots.png, run.log.

Readings I chose: grid = 8 rows x 5 columns, node k = row*5 + col (row-major). Exponential decay p(t) = p0*(p_end/p0)^(t/(T-1)) for both alpha and sigma, so the last step uses exactly 0.01 and 0.5. Z-score uses population sd. Seed 42; 40 distinct data rows as initial weights (rng.choice, replace=False); sample order = rng.integers. Topographic error: wrong if 1st and 2nd BMU are not 8-neighbours (Chebyshev distance > 1).

Reference check: plain-loop BMU + update vs NumPy version, same start and order, 200 steps: all BMUs identical, max weight difference 0.0.

Results: quantisation error 0.3679, topographic error 0.0467, nodes used 35/40, purity 0.9600.
CSV columns: node_assignments.csv = sample, species, bmu, row, col; som_weights.csv = node, row, col, Sepal.Length, Sepal.Width, Petal.Length, Petal.Width. Component plane column: Petal.Length.

Plot (all panels row 0 at top, columns 0-4, rows 0-7): setosa (blue circles) fills rows 6-7, versicolor (orange squares) rows 3-5, virginica (green triangles) rows 0-3, with some mixing of versicolor/virginica around rows 2-3. The U-matrix has a bright band at row 5 (high distances) which is the setosa border; the versicolor/virginica border is weak. Petal.Length goes smoothly from high (top) to low (bottom).

Lookups: zim_query not available; checked Generator.choice on numpy.org (https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html): replace sets "whether the sample is with or without replacement".

Not tested: reference check covers only the first 200 of 10,000 steps; no other seeds tried; U-matrix and topographic error have no separate loop check; no interactive Plotly HTML made.
