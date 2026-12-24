import numpy as np
from PIL import Image
import matplotlib.cm as cm

counts = np.fromfile("counts.bin", dtype="<u2").reshape((2000, 2000))  # row 0 first

# Logarithmic colour scale for escaped points; black for set (count 0).
# Normalised log value in [0,1]: log(count)/log(1000).
norm = np.zeros(counts.shape, dtype=np.float64)
mask = counts > 0
norm[mask] = np.log(counts[mask].astype(np.float64)) / np.log(1000.0)
# Use 'turbo' colormap (clearly distinct colours for 3, 10, 30, 100).
rgba = cm.turbo(norm)  # float RGBA
rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
rgb[~mask] = 0  # black for set

Image.fromarray(rgb).save("mandelbrot.png")

# Preview: 600x600, nearest-neighbour downsampling.
Image.fromarray(rgb).resize((600, 600), Image.NEAREST).save("preview.png")
print("wrote mandelbrot.png and preview.png")
