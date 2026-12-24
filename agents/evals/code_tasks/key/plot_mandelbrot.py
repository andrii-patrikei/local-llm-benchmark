import matplotlib
import numpy as np
from PIL import Image

counts = np.fromfile("counts.bin", "<u2").reshape(2000, 2000)
color = (matplotlib.colormaps["twilight_shifted"](np.log1p(np.arange(1001)) / np.log(1001))[:, :3] * 255).astype(np.uint8)
color[0] = 0
picture = Image.fromarray(color[counts])
picture.save("mandelbrot.png")
picture.resize((600, 600), Image.LANCZOS).save("preview.png")
