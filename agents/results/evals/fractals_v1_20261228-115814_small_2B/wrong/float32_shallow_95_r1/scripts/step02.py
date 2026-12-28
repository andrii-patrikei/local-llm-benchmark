import numpy as np
from fractal_lab import escape_count, mandelbrot, julia, escape_grid, zoom_view, area_estimate, inside_share

# The zoom parameters
c_center = -0.743643887037151 + 0.131825904205330j
width = 200
max_iter = 500
dtype = np.float32

# Zoom view around c_center
re_min, re_max, im_min, im_max = zoom_view(c_center[0], c_center[1], width)
print(f"Zoom view: re={re_min:.10f} to {re_max:.10f}, im={im_min:.10f} to {im_max:.10f}")
print(f"Width: {width}, Height: {width}")

# Compute escape counts for float64
counts64 = mandelbrot(re_min, re_max, im_min, im_max, width, width, max_iter, dtype=np.float64)
print(f"float64 counts shape: {counts64.shape}, dtype: {counts64.dtype}")

# Compute escape counts for float32
counts32 = mandelbrot(re_min, re_max, im_min, im_max, width, width, max_iter, dtype=np.float32)
print(f"float32 counts shape: {counts32.shape}, dtype: {counts32.dtype}")

# Compare pixel by pixel
diff = (counts64 != counts32)
print(f"Number of differing pixels: {np.sum(diff)}")
print(f"Percentage of differing pixels: {100 * np.sum(diff) / (width * width)}")

# Check agreement
agree = (counts64 == counts32)
print(f"Percentage of agreeing pixels: {100 * np.sum(agree) / (width * width)}")