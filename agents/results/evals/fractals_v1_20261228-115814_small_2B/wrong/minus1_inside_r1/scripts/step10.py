from fractal_lab import mandelbrot

# Test with different grid sizes
print("Testing different grid sizes:")
for n in [30, 50, 100, 200, 300, 500, 600]:
    result = mandelbrot(-2.0, 0.5, -1.25, 1.25, n, n, 1000)
    print(f"  n={n}: shape={result.shape}, last pixel={result[-1, -1]}")