import numpy as np
from fractal_lab import escape_count, mandelbrot, julia, escape_grid, zoom_view, escape_grid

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

# Check a few specific points that should be known
# c = -0.743643887037151 + 0.131825904205330i (the center point)
center = zoom_view_result[0], zoom_view_result[1], zoom_view_result[2], zoom_view_result[3]
print(f"\nCenter point: {center}")
print(f"  escape_count: {escape_count(center[0], center[1], max_iter)}")
print(f"  mandelbrot value: {counts64[center]}")

# c = -0.743643887037151 + 0.131825904205330i should be exactly at the center
# Since we're zooming at width 0.01, the center is exactly at the center
print(f"\nCheck: center point is at the exact center of zoom")

# Check nearby points
nearby = [(zoom_view_result[0], zoom_view_result[1], zoom_view_result[2], zoom_view_result[3]) + (0, 1, 0, 0),
          (zoom_view_result[0], zoom_view_result[1], zoom_view_result[2], zoom_view_result[3]) + (0, 0, 1, 0),
          (zoom_view_result[0], zoom_view_result[1], zoom_view_result[2], zoom_view_result[3]) + (1, 0, 0, 0),
          (zoom_view_result[0], zoom_view_result[1], zoom_view_result[2], zoom_view_result[3]) + (1, 1, 0, 0)]
print(f"\nNearby points (should escape at n=2 or 3):")
for i, p in enumerate(nearby):
    print(f"  {p}: escape_count={escape_count(*p, max_iter)}, mandelbrot={counts64[p]}")