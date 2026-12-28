from fractal_lab import escape_count

# Test escape_count(-1, 0, 10000) - the core test
result = escape_count(-1, 0, 10000)
print(f"escape_count(-1, 0, 10000) = {result}")

# Also test with different max_iter values
for max_iter in [10000, 5000, 2000, 1000, 500, 100]:
    result = escape_count(-1, 0, max_iter)
    print(f"escape_count(-1, 0, {max_iter}) = {result}")

# Test with decimal precision
result_decimal = escape_count_decimal("0.0", "0", 10000, digits=50)
print(f"escape_count_decimal('0.0', '0', 10000) = {result_decimal}")

# Test with different starting points (should all give 10000 if c=-1 never escapes)
for z0 in [0+0j, 1+0j, 0+1j, 0+0.5j]:
    result = escape_count(z0.real, z0.imag, 1000)
    print(f"escape_count({z0.real}+{z0.imag}j, 1000) = {result}")

# Test with z0=0 (Mandelbrot case)
result_z0 = escape_count(0.0, 0.0, 10000)
print(f"escape_count(0.0, 0.0, 10000) = {result_z0}")