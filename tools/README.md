# llm_tools: plot checks for a local coding model

Small, tested helpers that catch the plot bugs seen in this benchmark **before** a figure is saved. They were built from what the best Claude runs did by hand (see [CLAUDE_COMPARISON.md](../docs/CLAUDE_COMPARISON.md)) and from the bugs Qwen made.

| Helper | Catches | Bug it would have caught |
|---|---|---|
| `check_figure(fig)` | text cut off at the edge, text overlapping text, legends over data or colourbars, scatter points hidden under others (neighbour search: 240,000 points in under a second), **lines drawn exactly on top of each other**, panels with different image origins | Qwen: legend over a curve (C++ precision), shared nodes hiding points (SOM v1), flipped panels (SOM, Mandelbrot); Opus low: legend overlap it fixed but never re-checked |
| `check_plotly(fig or "file.html")` | `customdata` not one row per point, `hovertemplate` asking for missing values, "log scale" title on a linear axis, **animations** (slider steps or buttons pointing to missing frames, frames updating the wrong number of traces, animated axes without a fixed range), **files over 20 MB**, **over 100,000 points in a non-WebGL trace** | Qwen: hover data only on the first point (R precision, Plotly SOM); "log scale" bar chart that was linear |
| `grid_imshow(ax, values, origin="lower")` | draws a (rows, cols) grid so cell (r, c) sits at x = c, y = r; scatter at (col, row) always lines up | Orientation mismatches between heatmap and scatter panels |
| `jitter_in_cells(cells, rng)` | spreads points sharing a grid cell without overlaps, each point stays in its cell | Hidden SOM samples |

## Version 0.2.0 (what changed and why)

- **Hidden points, O(n) instead of O(n²).** The old check compared every point with every other point. Qwen found the problem during the logistic-map run: 240,000 points would have needed 858 GB. The new check sorts points into small cells and compares only neighbours. It gives exactly the same answer (tested against the old method on 200 random cases, including duplicates and ties) and handles 240,000 points in about 0.3 s.
- **Hidden lines (new).** In every Python precision run, gmpy2 and mpmath gave identical results, so one line sat exactly on top of the other: 5 entries in the legend, 3 lines on screen. The check flags a line covered by a later one with the same or wider width and the same style; a thinner or dotted line on top is fine. On the real plot scripts from runs P12, P13 and P14 it flags exactly the two hidden lines.
- **Plotly animations (new).** Checks what the model cannot see in a static view: slider and button targets, frame structure, fixed axis ranges. Frames are read from saved HTML files too.
- **Size checks (new).** Warns about files over 20 MB and huge non-WebGL scatter traces.

## Install into the Unsloth Studio sandbox Python

```bash
git clone https://github.com/andrii-patrikei/local-llm-benchmark ~/local-llm-benchmark
uv pip install --python ~/.unsloth/studio/unsloth_studio/bin/python ~/local-llm-benchmark/tools
```

Tested with Unsloth Studio v0.1.933-beta and v0.1.934-beta. To update after a `git pull`, replace only this package and leave the environment's NumPy and matplotlib untouched (a plain `--reinstall` also upgrades them, which changes the benchmark environment):

```bash
uv pip install --python ~/.unsloth/studio/unsloth_studio/bin/python --no-deps --reinstall-package llm-tools ~/local-llm-benchmark/tools
``` Installing into the studio Python (not a per-chat package folder) keeps it available in every chat. Only NumPy and matplotlib are required; `check_plotly` works on a Plotly figure or a saved HTML file without importing Plotly.

## Use

```python
from llm_tools import check_figure, check_plotly, grid_imshow, jitter_in_cells

fig, (a1, a2) = plt.subplots(1, 2, constrained_layout=True)
grid_imshow(a1, umatrix, origin="lower")             # umatrix shape (rows, cols)
xy = jitter_in_cells(np.c_[cols, rows], rng)          # one (col, row) per sample
a2.scatter(xy[:, 0], xy[:, 1], s=14, label="setosa")
fig.legend(loc="outside lower center")
check_figure(fig)                                     # prints "OK" or a list of problems
fig.savefig("som.png")

fig_plotly.write_html("plot.html", include_plotlyjs=True)
check_plotly("plot.html")                             # also: python -m llm_tools.plotly_check plot.html
```

## Tests

`python tests/test_llm_tools.py` checks that every helper flags a known-bad case and passes a known-good one, including real HTML files from the benchmark when present.

Run on the benchmark's own SOM plots, `check_figure` passed only Opus max's figures (the one run that placed jitter to avoid collisions) and flagged 4 to 37 of 150 nearly hidden points in every other run's sample panel (Opus low 4, Opus high 12, Sonnet 15, Haiku 37).
