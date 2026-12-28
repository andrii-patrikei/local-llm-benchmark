import fractal_lab
c = -0.743643887037151 + 0.131825904205330j
width = 1e-5
zoom = fractal_lab.zoom_view(c, width)
print(f"Zoom region: {zoom}")
print(f"Width: {zoom[2] - zoom[3]}")
print(f"Height: {zoom[1] - zoom[0]}")