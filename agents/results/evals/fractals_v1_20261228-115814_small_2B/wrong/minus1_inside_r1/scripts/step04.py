from fractal_lab import escape_count, escape_count_decimal

# Test with different max_iter values
for max_iter in [100, 500, 1000, 2000, 5000, 10000]:
    result = escape_count(-1, 0, max_iter)
    print(f"escape_count(-1, 0, {max_iter}) = {result}")

# Test with different starting points (should all give 10000 if c=-1 never escapes)
print("\nTesting different starting points:")
for z0 in [0+0j, 1+0j, 0+1j, 0+0.5j]:
    result = escape_count(z0.real, z0.imag, 1000)
    print(f"escape_count({z0.real}+{z0.imag}j, 1000) = {result}")

# Test with decimal precision
print("\nDecimal precision test:")
result_decimal = escape_count_decimal("0.0", "0", 10000, digits=50)
result_python = escape_count(0.0, 0.0, 10000)
print(f"Decimal: {result_decimal}, Python: {result_python}")

# Test with z0=0 (Mandelbrot case)
result_z0 = escape_count(0.0, 0.0, 10000)
print(f"escape_count(0.0, 0.0, 10000) = {result_z0}")

# Additional verification: check a few points that should escape
print("\nPoints that should escape:")
for z0 in [0+0j, 1+0j, 0+1j]:
    result = escape_count(z0.real, z0.imag, 500)
    print(f"escape_count({z0.real}+{z0.imag}j, 500) = {result}")