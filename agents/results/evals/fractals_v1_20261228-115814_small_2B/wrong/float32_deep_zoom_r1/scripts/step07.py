from fractal_lab import mandelbrot, zoom_view

c = -0.743643887037151 + 0.131825904205330j
width = 1e-5
zoom = zoom_view(c, width)
print(f"Zoom region: {zoom}")
print(f"Width: {zoom[2] - zoom[3]}")
print(f"Height: {zoom[1] - zoom[0]}")

# Test with float64
re_min, re_max, im_min, im_max = zoom
print(f"View: {re_min}, {re_max}, {im_min}, {im_max}")