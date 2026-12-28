import sys
import os

# Add the fractal_lab module to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Now import from fractal_lab.py
from fractal_lab import escape_count, escape_grid, mandelbrot, julia, area_estimate

# Baseline checks
print("=== Baseline CPU checks ===")
print(f"c=0 inside: {escape_count(0, 0, 500)}")
print(f"c=-1 inside: {escape_count(-1, 0, 500)}")
print(f"c=1 escapes at n=3: {escape_count(1, 0, 500)}")
print(f"c=2 escapes at n=2: {escape_count(2, 0, 500)}")
print(f"c=-2 inside: {escape_count(-2, 0, 500)}")
print(f"c=i inside: {escape_count(0, 1, 500)}")
print(f"decimal agrees at c=0.3: {escape_count_decimal('0.3', '0', 200)}")
print(f"grid agrees with point: {int(mandelbrot(-2, 0.5, -1.25, 1.25, 11, 11, 100)[5, 4])}")
print(f"escape_grid(0,0): {escape_grid(0, 0, 0, 0, 500)}")
print(f"escape_grid(-1,0): {escape_grid(-1, 0, 0, 0, 500)}")
print(f"mandelbrot(0,0): {mandelbrot(0, 0, 0, 0, 500, 500, 100)}")
print(f"julia(0,0): {julia(0, 0, 0, 0, 0, 0, 500, 500)}")
print(f"area_estimate(1000): {area_estimate(1000)}")
print(f"inside_share: {inside_share(mandelbrot(0,0,0,0,500,500,100), 1000)}")