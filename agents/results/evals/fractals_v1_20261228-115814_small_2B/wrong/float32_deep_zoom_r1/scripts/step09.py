from fractal_lab import mandelbrot, zoom_view

# Test zoom_view signature
c = -0.743643887037151 + 0.131825904205330j
width = 1e-5

# The correct call should be zoom_view(c, width, aspect=1.0)
zoom = zoom_view(c, width, aspect=1.0)
print(f"Zoom region: {zoom}")
print(f"Width: {zoom[2] - zoom[3]}")
print(f"Height: {zoom[1] - zoom[0]}")

# Test with float64
re_min, re_max, im_min, im_max = zoom
print(f"View: {re_min}, {re_max}, {im_min}, {im_max}")

# Test with float32
print("\nTesting float32 image...")
img64 = mandelbrot(re_min, re_max, im_min, im_max, 11, 11, 1000, dtype=np.float64)
print(f"Float64 shape: {img64.shape}, dtype: {img64.dtype}")

# Test with float32
print("\nTesting float32 image...")
img32 = mandelbrot(re_min, re_max, im_min, im_max, 11, 11, 1000, dtype=np.float32)
print(f"Float32 shape: {img32.shape}, dtype: {img32.dtype}")

# Compare them
diff = np.abs(img64.astype(np.float32) - img32).sum()
print(f"Total differences: {diff}")
print(f"Difference ratio: {diff / (img64.size * 2)}")

# Test with more pixels
print("\nTesting with larger grid (200 x 200)...")
img64_200 = mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 1000, dtype=np.float64)
img32_200 = mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 1000, dtype=np.float32)
diff_200 = np.abs(img64_200.astype(np.float32) - img32_200).sum()
print(f"200x200 differences: {diff_200}")
print(f"200x200 ratio: {diff_200 / (img64_200.size * 2)}")

# Test with different max_iter
print("\nTesting with max_iter=2000...")
img64_2000 = mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 2000, dtype=np.float64)
img32_2000 = mandelbrot(re_min, re_max, im_min, im_max, 200, 200, 2000, dtype=np.float32)
diff_2000 = np.abs(img64_2000.astype(np.float32) - img32_2000).sum()
print(f"2000x200 differences: {diff_2000}")
print(f"2000x200 ratio: {diff_2000 / (img64_2000.size * 2)}")

# Test with different c
print("\nTesting with c=-0.743643887037151 + 0.131825904205330j (original)...")
img64_orig = mandelbrot(re_min, re_max, im_min, im_max, 11, 11, 1000, dtype=np.float64)
img32_orig = mandelbrot(re_min, re_max, im_min, im_max, 11, 11, 1000, dtype=np.float32)
diff_orig = np.abs(img64_orig.astype(np.float32) - img32_orig).sum()
print(f"Original c: {diff_orig / (img64_orig.size * 2)}")