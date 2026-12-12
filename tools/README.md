# llm_tools: plot checks for a local coding model

Small, tested helpers that catch the plot bugs seen in this benchmark **before** a figure is saved. They were built from what the best Claude runs did by hand (see [CLAUDE_COMPARISON.md](../docs/CLAUDE_COMPARISON.md)) and from the bugs Qwen made.

| Helper | Catches | Bug it would have caught |
|---|---|---|
| `check_figure(fig)` | text cut off at the edge, text overlapping text, legends over data or colourbars, scatter points hidden under others, panels with different image origins | Qwen: legend over a curve (C++ precision), shared nodes hiding points (SOM v1), flipped panels (SOM, Mandelbrot); Opus low: legend overlap it fixed but never re-checked |
| `check_plotly(fig or "file.html")` | `customdata` not one row per point, `hovertemplate` asking for missing values, "log scale" title on a linear axis | Qwen: hover data only on the first point (R precision, Plotly SOM); "log scale" bar chart that was linear |
| `grid_imshow(ax, values, origin="lower")` | draws a (rows, cols) grid so cell (r, c) sits at x = c, y = r; scatter at (col, row) always lines up | Orientation mismatches between heatmap and scatter panels |
| `jitter_in_cells(cells, rng)` | spreads points sharing a grid cell without overlaps, each point stays in its cell | Hidden SOM samples |

## Install into the Unsloth Studio sandbox Python

```bash
git clone https://github.com/andrii-patrikei/local-llm-benchmark ~/local-llm-benchmark
uv pip install --python ~/.unsloth/studio/unsloth_studio/bin/python ~/local-llm-benchmark/tools
```

Tested with Unsloth Studio v0.1.933-beta. Installing into the studio Python (not a per-chat package folder) keeps it available in every chat. Only NumPy and matplotlib are required; `check_plotly` works on a Plotly figure or a saved HTML file without importing Plotly.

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
