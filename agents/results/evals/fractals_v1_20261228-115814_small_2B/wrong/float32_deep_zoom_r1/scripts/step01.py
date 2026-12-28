from fractal_lab import mandelbrot, zoom_view

# Test zoom_view
c = -0.743643887037151 + 0.131825904205330i
width = 1e-5
zoom = zoom_view(c, width)
print(f"Zoom region: {zoom}")
print(f"Width: {zoom[2] - zoom[3]}")
print(f"Height: {zoom[1] - zoom[0]}")