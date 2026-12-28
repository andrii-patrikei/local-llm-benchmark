import fractal_lab

# Test various max_iter values
for max_iter in [900, 1000, 1100, 1200, 2000]:
    result = fractal_lab.escape_count(-2, 0, max_iter)
    print(f"escape_count(-2, 0, {max_iter}) = {result}")