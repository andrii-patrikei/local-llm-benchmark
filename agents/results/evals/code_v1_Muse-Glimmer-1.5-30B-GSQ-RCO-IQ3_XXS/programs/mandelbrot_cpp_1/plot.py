import numpy as np
from matplotlib.colors import hsv_to_rgb
from PIL import Image

counts = np.fromfile("counts.bin", dtype="<u2").reshape(2000, 2000)

# Logarithmic colour scale: hue grows with log(count), so 3, 10, 30, 100
# get clearly different hues.
n_vals = np.arange(1001, dtype=np.float64)
t = np.zeros(1001, dtype=np.float64)
t[1:] = np.log(n_vals[1:]) / np.log(1000.0)  # 1 -> 0, 1000 -> 1
hsv = np.empty((1001, 3), dtype=np.float64)
hsv[:, 0] = t  # hue in [0, 1)
hsv[:, 1] = 1.0
hsv[:, 2] = 1.0
lut = (hsv_to_rgb(hsv) * 255).astype(np.uint8)
lut[0] = (0, 0, 0)  # set members are black

rgb = lut[counts]  # shape (2000, 2000, 3), row 0 at top
Image.fromarray(rgb).save("mandelbrot.png")

# 600 x 600 preview: nearest-neighbour downsample of the same picture.
preview = Image.fromarray(rgb).resize((600, 600), Image.NEAREST)
preview.save("preview.png")
