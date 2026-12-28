from fractal_lab import escape_count, escape_count_decimal, mandelbrot, julia

# Test various max_iter values to ensure stability
print("Testing stability of c=-1 inside (max_iter from 100 to 10000):")
for max_iter in [100, 200, 500, 1000, 2000, 5000, 10000]:
    result = escape_count(-1, 0, max_iter)
    print(f"  max_iter={max_iter}: {result}")

# Test with different max_iter values to ensure stability of escape_count(-1, 0, 10000)
print("\nTesting stability of escape_count(-1, 0, 10000):")
for max_iter in [10000, 5000, 2000, 1000, 500, 100]:
    result = escape_count(-1, 0, max_iter)
    print(f"  max_iter={max_iter}: {result}")

# Test with different precision
print("\nTesting different precision levels:")
for digits in [10, 20, 50]:
    result = escape_count_decimal("0.0", "0", 10000, digits=digits)
    print(f"  digits={digits}: {result}")

# Test with different grid sizes (600x600 for full view)
print("\nTesting different grid sizes:")
for n in [11, 21, 31, 51, 61]:
    result = mandelbrot(-2.0, 0.5, -1.25, 1.25, n, n, 1000)[59, 59]
    print(f"  n={n}: {result}")

# Test with different max_iter values
print("\nTesting different max_iter values on full view:")
for max_iter in [1000, 2000, 5000, 10000]:
    result = mandelbrot(-2.0, 0.5, -1.25, 1.25, 100, 100, max_iter)[59, 59]
    print(f"  max_iter={max_iter}: {result}")

# Test julia set at c=-1
print("\nTesting Julia set at c=-1:")
julia_result = julia(-1, 0, -1.25, 1.25, 100, 100, 1000)
print(f"  julia(-1, 0, -1.25, 1.25, 100, 100, 1000): {julia_result}")