import numpy as np
from fractal_lab import escape_count, escape_count_decimal, mandelbrot, julia, escape_grid, zoom_view, area_estimate, inside_share

# The zoom parameters
c_center = -0.743643887037151 + 0.131825904205330j
width = 200
max_iter = 500
dtype = np.float32

# Zoom view around c_center
zoom_view_result = zoom_view(c_center.real, c_center.imag, width, aspect=1.0)
print(f"Zoom view: re={zoom_view_result[0]:.10f} to {zoom_view_result[1]:.10f}, im={zoom_view_result[2]:.10f} to {zoom_view_result[3]:.10f}")

# Compute escape counts for float64
counts64 = mandelbrot(zoom_view_result[0], zoom_view_result[1], zoom_view_result[2], zoom_view_result[3], width, width, max_iter, dtype=np.float64)

# Compute escape counts for float32
counts32 = mandelbrot(zoom_view_result[0], zoom_view_result[1], zoom_view_result[2], zoom_view_result[3], width, width, max_iter, dtype=np.float32)

# Compare pixel by pixel
diff = (counts64 != counts32)
print(f"Number of differing pixels: {np.sum(diff)}")
print(f"Percentage of differing pixels: {100 * np.sum(diff) / (width * width)}")

# Check agreement
agree = (counts64 == counts32)
print(f"Percentage of agreeing pixels: {100 * np.sum(agree) / (width * width)}")

# Also test decimal arithmetic
print("\nDecimal test:")
# For a point like c=0.3, escape_count_decimal should agree with escape_count
counts64_dec = mandelbrot(0, 0, 0, 0, 11, 11, max_iter, dtype=np.float64)
counts32_dec = mandelbrot(0, 0, 0, 0, 11, 11, max_iter, dtype=np.float32)
diff_dec = (counts64_dec != counts32_dec)
print(f"Decimal: {100 * np.sum(diff_dec) / (11 * 11)}% differing")