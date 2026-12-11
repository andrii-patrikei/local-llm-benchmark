# SOM on iris: report

Files (all in ./sonnet): som.py, iris.csv, node_assignments.csv, som_weights.csv, som_plots.png, som_plots.html (interactive Plotly, offline), run.log.

## Environment
Python 3.13.18, numpy 2.5.3, matplotlib 3.11.2, plotly 7.2.0, R 4.3.3. Nothing missing, nothing installed.

## Spec readings I used
- Grid 8 columns (x) by 5 rows (y); node = row*8 + col. All plots: origin lower-left, x = column 0..7, y = row 0..4 (up).
- Z-score uses population std (ddof=0).
- Exponential decay applies to both alpha and sigma: v(t) = v0*(v1/v0)^(t/(T-1)), so the end value is reached exactly at the last step.
- Seed 42. The same rng draws the 40 initial rows (without replacement) and then all 10,000 sample indices up front, so fast and reference versions get identical input.
- Topographic error: first and second BMU count as adjacent if Chebyshev grid distance <= 1 (8 neighbours).
- Purity: each used node votes for its majority species; purity = sum of majority counts / 150.
- U-matrix: mean Euclidean distance (4 z-scored features) from each node to its 8-neighbourhood (fewer at edges).

## Reference check
Plain-loop BMU search and update (train_ref) vs vectorised (train_fast), same start and sample order:
max |difference| in weights: 1.1e-16 (1 step), 5.6e-17 (5), 2.2e-16 (50), 2.8e-17 (full 10,000). BMU choice also identical for all 150 samples.

## Results
- Quantisation error: 0.3679 (z units). Note the untrained init (40 raw data rows as weights) scores 0.3590, slightly lower, because every node starts exactly on a data point. The final small sigma/alpha leave the map smoothed rather than tightly fitted; QE is not a strong sign of quality here. I did not tune anything to change this.
- Topographic error (8 nb): 0.0467
- Nodes used: 35 / 40
- Purity: 0.9600

## Files and columns
- node_assignments.csv: sample, species, node, col, row
- som_weights.csv: node, col, row, Sepal.Length_z, Sepal.Width_z, Petal.Length_z, Petal.Width_z
- Component plane plotted: Petal.Length_z.

## Plot description (som_plots.png, viewed)
Left, U-matrix: low values (dark) on the left and right sides, a bright ridge along column 5 (rows 0-4, brightest at row 0), another high patch around columns 4-6. So there is a clear boundary between the right block and the rest. Middle, samples on the grid (blue circle setosa, orange square versicolor, green triangle virginica, jittered +/-0.3, light grey U-matrix behind): setosa fills columns 6-7, virginica columns 0-2, versicolor columns 2-5 in the middle, with a little mixing at the versicolor/virginica border (cols 2-4). Setosa sits on the far side of the U-matrix ridge. Right, Petal.Length_z: high on the left (virginica side), falling smoothly to low on the right (setosa side), consistent with the other panels. Axes are numbered the same in all three.

## Documentation looked up
zim_query is unavailable. I did not look up any function on the web; I used only numpy/matplotlib/plotly calls I know (np.argmin, argsort, unique, default_rng.choice/integers/uniform, plt.imshow with origin/extent, fig.legend, Plotly add_heatmap/add_scatter). The one error (Plotly rejecting matplotlib colour names "tab:blue") was fixed with hex colours. No page is cited.

## Not tested
- Other seeds, so no variance of QE/TE/purity across seeds.
- Equivalence of the two versions for other grid sizes or other decay readings (e.g. t/T instead of t/(T-1)).
- The interactive som_plots.html was written but not opened in a browser.
- Memory use was not measured (ran under ulimit -v 3000000; data is tiny).
- Z-scoring with ddof=1 was not compared.
- No comparison against another SOM library.
- The U-matrix was computed with loops only, not cross-checked by a second implementation.
