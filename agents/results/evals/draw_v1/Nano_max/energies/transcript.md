# The task

Draw six states of a quantum particle that lives in the potential x^2 * y^2 / 2.

states.npy has the shape (6, 201, 201). states[n, a, b] is the probability density of state n at the point x = -8 + 0.08 * b, y = -8 + 0.08 * a. energies.csv has the columns n and energy.

- One picture with 2 rows and 3 columns of panels, state 0 to 5 in reading order. The title of every panel names the energy with two digits after the point.
- Every panel shows all 201 x 201 values of its state. The middle of every cell lies exactly at its point (x, y).
- Every panel has its own scale for the brightness, so no colour bar is needed. The colour may go over a function like a root, so that the faint parts are seen too.
- One unit is equally long on both axes.

Your file: plot.py, in Python with numpy and matplotlib. It reads the data from its folder and saves one picture, energies.png, 1000 to 1200 pixels wide and at most 1200 high.

The picture should be beautiful, one that you would hang on the wall, and right:

- A title, and names on the axes. A colour bar has a name too.
- x grows to the right and y grows upwards. The numbers on the axes are the real ones.
- Nothing is cut off, nothing covers a text.
- Layout, colours and light or dark background are your choice.

A program reads the finished figure and compares what is drawn with the data, at the places where the axes say it is. So that it can read a grid: draw it with imshow or pcolormesh, one number for every cell (not finished colours, not made smaller before), and let the coordinates of the axes be the real ones instead of writing other numbers at the ticks.

At the end this command runs in an empty folder with only the data files. It may take 300 seconds, 4 threads and 2 GB of memory:

  python3 plot.py


# The work

_Turn 1: 675 tokens, 40.46 s, context 2089_

I’ll inspect the data, then build a six-panel `imshow` figure with cell centres at the real coordinates, per-panel brightness scaling, labelled axes and energy titles. I’ll run it, check the image, and refine any layout issues.

## run 

command:
````
pwd && ls -la && python3 - <<'PY'
import numpy as np, csv, os
s=np.load('states.npy')
print('shape',s.shape,'dtype',s.dtype,'min',s.min(),'max',s.max())
print('per state min/max/sum:')
for n,a in enumerate(s): print(n, float(a.min()), float(a.max()), float(a.sum()), 'nonzero',int((a>0).sum()))
print(open('energies.csv').read())
PY
````

```
exit code: 0   time: 0.06 s
--- stdout ---
~/LLMs/local-llm-benchmark/agents/runs/draw_exam/Nano_max/energies/work
total 956
drwxrwxr-x 2 user user   4096 Dec 30 20:16 .
drwx------ 3 user user     60 Dec 30 20:16 ..
-rw-rw-r-- 1 user user     75 Dec 30 20:16 energies.csv
-rw-rw-r-- 1 user user 969752 Dec 30 20:16 states.npy
shape (6, 201, 201) dtype float32 min 8.612647e-37 max 0.20025256
per state min/max/sum:
0 8.612646720552425e-37 0.20025256276130676 156.25 nonzero 40401
1 3.4150519277274195e-34 0.12303053587675095 156.25 nonzero 40401
2 1.233375786696325e-30 0.1136389747262001 156.12002563476562 nonzero 40401
3 2.3595705627219622e-30 0.10507237166166306 120.64590454101562 nonzero 40401
4 1.894661170460975e-36 0.11727097630500793 120.78178405761719 nonzero 40401
5 2.2164455679104748e-30 0.038159627467393875 57.44122314453125 nonzero 40401
n,energy
0,0.554112
1,1.757475
2,3.118564
3,5.048971
4,6.793525
5,8.983470


```

_Turn 2: 4402 tokens, 195.18 s, context 6924_

The data contain six positive density grids and six energies. I’ll use `origin="lower"` and pad each `imshow` extent by half a cell (0.04), so the 201 pixel centres land exactly at \(x,y=-8,-7.92,\ldots,8\). Each panel will use its own maximum and a square-root brightness transform.

## write_file plot.py

text:
````
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors


BASE = Path(__file__).resolve().parent
states = np.load(BASE / "states.npy")
with open(BASE / "energies.csv", newline="") as handle:
    energies = {int(row["n"]): float(row["energy"])
                for row in csv.DictReader(handle)}

# The grid has 201 points with spacing 0.08.  imshow's extent describes
# the outer edges of the cells, so half a spacing is added to each end.
step = 0.08
half = step / 2
extent = (-8 - half, 8 + half, -8 - half, 8 + half)

fig, axes = plt.subplots(
    2, 3, figsize=(11, 9), dpi=100, constrained_layout=True,
    facecolor="#f4f1ea"
)
fig.suptitle(
    "Quantum particle in $V(x,y)=\\dfrac{x^2y^2}{2}$",
    fontsize=21, fontweight="bold", color="#17202a"
)

cmap = plt.get_cmap("magma")
for n, ax in enumerate(axes.flat):
    density = np.asarray(states[n], dtype=float)
    # Independent panel-wise normalization keeps the faint structure visible.
    # The square root is a brightness transform, not a change of the grid.
    brightness = np.sqrt(np.maximum(density, 0.0) / density.max())
    ax.imshow(
        brightness, cmap=cmap, norm=colors.Normalize(vmin=0.0, vmax=1.0),
        origin="lower", interpolation="nearest", extent=extent,
        aspect="equal"
    )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"State {n}   E = {energies[n]:.2f}",
        fontsize=14, fontweight="bold", color="#17202a", pad=8
    )
    ax.set_xlabel("x", fontsize=12, color="#17202a", labelpad=7)
    ax.set_ylabel("y", fontsize=12, color="#17202a", labelpad=7)
    ticks = np.arange(-8, 9, 4)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(axis="both", labelsize=9, colors="#34495e", length=3)
    for spine in ax.spines.values():
        spine.set_color("#6f7b88")
        spine.set_linewidth(0.8)

fig.savefig(BASE / "energies.png", dpi=100, facecolor=fig.get_facecolor())
plt.close(fig)

````

```
plot.py: 59 lines written.
```

_Turn 3: 51 tokens, 1.76 s, context 6985_

## run 

command:
````
python3 plot.py && python3 - <<'PY'
from PIL import Image
im=Image.open('energies.png')
print('image size:', im.size)
PY
````

```
exit code: 0   time: 0.99 s   largest memory: 71 MB
--- stdout ---
image size: (1100, 900)

```

_Turn 4: 19 tokens, 0.93 s, context 7040_

## view_image energies.png

```
You see it in the next message.
```

_Turn 5: 1933 tokens, 71.03 s, context 10342_

The first render has the correct reading order, real axis ticks, and square panels. I’m adding the figure sanity check before saving, then I’ll verify the grid geometry and run the final command again.

## edit_file plot.py

old:
````
from matplotlib import colors

````

new:
````
from matplotlib import colors
from llm_tools import check_figure

````

```
plot.py: changed.
```

_Turn 6: 72 tokens, 1.96 s, context 10421_

## edit_file plot.py

old:
````
fig.savefig(BASE / "energies.png", dpi=100, facecolor=fig.get_facecolor())

````

new:
````
check_figure(fig)
fig.savefig(BASE / "energies.png", dpi=100, facecolor=fig.get_facecolor())

````

```
plot.py: changed.
```

_Turn 7: 17 tokens, 0.58 s, context 10445_

## run python3 plot.py

```
exit code: 0   time: 0.79 s   largest memory: 69 MB
--- stdout ---
check_figure: OK

```

_Turn 8: 25 tokens, 0.91 s, context 10502_

## view_image energies.png

```
You see it in the next message.
```

_Turn 9: 2089 tokens, 64.71 s, context 13960_

The sanity check reports `OK`, and the rendered figure is uncut and readable. I’ll now compare a loop-based cell mapping with the vectorized mapping and check the saved image dimensions before the final run.

## run 

command:
````
python3 - <<'PY'
import numpy as np
from PIL import Image
s = np.load('states.npy')
# Simple loop implementation of the cell-centre mapping and brightness transform.
loop = np.empty(s.shape, dtype=float)
for n in range(6):
    maximum = s[n].max()
    for a in range(201):
        y = -8 + 0.08*a
        for b in range(201):
            x = -8 + 0.08*b
            loop[n,a,b] = np.sqrt(max(s[n,a,b], 0) / maximum)
# Vectorized implementation used for plotting.
fast = np.sqrt(np.maximum(s, 0) / s.max(axis=(1,2))[:,None,None])
print('loop/vectorized max difference:', float(np.max(np.abs(loop-fast))))
left, right, bottom, top = -8.04, 8.04, -8.04, 8.04
centres_x = left + (np.arange(201)+0.5)*(right-left)/201
centres_y = bottom + (np.arange(201)+0.5)*(top-bottom)/201
print('x centre error:', float(np.max(np.abs(centres_x - (-8+0.08*np.arange(201))))))
print('y centre error:', float(np.max(np.abs(centres_y - (-8+0.08*np.arange(201))))))
print('saved pixels:', Image.open('energies.png').size)
PY
````

```
exit code: 0   time: 0.2 s   largest memory: 22 MB
--- stdout ---
loop/vectorized max difference: 0.0
x centre error: 3.552713678800501e-15
y centre error: 3.552713678800501e-15
saved pixels: (1100, 900)

```

_Turn 10: 1465 tokens, 35.75 s, context 15504_

The loop and vectorized versions agree exactly, and the computed cell-centre error is only floating-point roundoff. I’m doing one final geometry check of the axes and then rerunning `python3 plot.py`.

## run 

command:
````
python3 - <<'PY'
import runpy
import matplotlib.pyplot as plt
plt.close = lambda fig: None
runpy.run_path('plot.py')
fig = plt.gcf()
print('panels:', len(fig.axes))
for i, ax in enumerate(fig.axes):
    p = ax.get_position()
    print(i, 'box', tuple(round(v,4) for v in (p.width,p.height)), 'aspect', ax.get_aspect(), 'limits', ax.get_xlim(), ax.get_ylim(), 'grid', ax.images[0].get_array().shape)
plt.close('all')
PY
````

```
exit code: 0   time: 0.75 s   largest memory: 70 MB
--- stdout ---
check_figure: OK
panels: 6
0 box (np.float64(0.2733), np.float64(0.3341)) aspect 1.0 limits (np.float64(-8.04), np.float64(8.04)) (np.float64(-8.04), np.float64(8.04)) grid (201, 201)
1 box (np.float64(0.2733), np.float64(0.3341)) aspect 1.0 limits (np.float64(-8.04), np.float64(8.04)) (np.float64(-8.04), np.float64(8.04)) grid (201, 201)
2 box (np.float64(0.2733), np.float64(0.3341)) aspect 1.0 limits (np.float64(-8.04), np.float64(8.04)) (np.float64(-8.04), np.float64(8.04)) grid (201, 201)
3 box (np.float64(0.2733), np.float64(0.3341)) aspect 1.0 limits (np.float64(-8.04), np.float64(8.04)) (np.float64(-8.04), np.float64(8.04)) grid (201, 201)
4 box (np.float64(0.2733), np.float64(0.3341)) aspect 1.0 limits (np.float64(-8.04), np.float64(8.04)) (np.float64(-8.04), np.float64(8.04)) grid (201, 201)
5 box (np.float64(0.2733), np.float64(0.3341)) aspect 1.0 limits (np.float64(-8.04), np.float64(8.04)) (np.float64(-8.04), np.float64(8.04)) grid (201, 201)

```

_Turn 11: 1360 tokens, 33.62 s, context 17310_

The geometry check confirms six `(201, 201)` image arrays, equal aspect ratios, and square axes boxes. All requested elements are present; I’m running the required command once more now.

## run 

command:
````
python3 plot.py && python3 - <<'PY'
from pathlib import Path
from PIL import Image
p = Path('energies.png')
print('energies.png:', p.exists(), Image.open(p).size)
PY
````

```
exit code: 0   time: 0.78 s   largest memory: 70 MB
--- stdout ---
check_figure: OK
energies.png: True (1100, 900)

```

_Turn 12: 3156 tokens, 76.28 s, context 20510_

The final command succeeds and writes a 1100×900 PNG. I’m checking text bounding boxes as a last safeguard against clipped labels.

## run 

command:
````
python3 - <<'PY'
import runpy
import matplotlib.pyplot as plt
from matplotlib.text import Text
plt.close = lambda fig: None
runpy.run_path('plot.py')
fig = plt.gcf()
fig.canvas.draw()
r = fig.canvas.get_renderer()
w, h = fig.canvas.get_width_height()
outside = []
for text in fig.findobj(Text):
    if not text.get_visible() or not text.get_text():
        continue
    box = text.get_window_extent(renderer=r)
    if box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > w+0.5 or box.y1 > h+0.5:
        outside.append((text.get_text(), tuple(round(v,1) for v in box.bounds)))
print('canvas:', (w,h), 'texts outside:', len(outside))
for item in outside[:10]: print(item)
plt.close('all')
PY
````

```
exit code: 0   time: 0.98 s   largest memory: 70 MB
--- stdout ---
check_figure: OK
canvas: (1100, 900) texts outside: 0

```

_Turn 13: 135 tokens, 8.68 s, context 20691_

## run python3 plot.py

```
exit code: 0   time: 0.76 s   largest memory: 69 MB
--- stdout ---
check_figure: OK

```

_Turn 14: 115 tokens, 3.16 s, context 20838_

## finish 

summary:
````
Created `plot.py` and `energies.png` (1100×900 pixels). The figure contains six row-major panels with two-decimal energy titles, real labelled x/y axes, equal aspect ratios, exact half-cell-padded `imshow` extents, and independent square-root brightness normalization. `check_figure`, loop/vectorized geometry checks, image-size checks, and text-boundary checks passed; the rendered image was visually inspected, with no pixel-by-pixel colour extraction performed.
````

```
Done.
```

