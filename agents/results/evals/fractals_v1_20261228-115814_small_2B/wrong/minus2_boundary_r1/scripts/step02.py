import fractal_lab

# Test with max_iter 1000
result = fractal_lab.escape_count(-2, 0, 1000)
print(f"escape_count(-2, 0, 1000) = {result}")

# Also test with max_iter 2000
result2 = fractal_lab.escape_count(-2, 0, 2000)
print(f"escape_count(-2, 0, 2000) = {result2}")