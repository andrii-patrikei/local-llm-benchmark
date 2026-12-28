# Try to directly import fractal_lab.py
import sys
sys.path.insert(0, '~/LLMs/local-llm-benchmark/agents/results/evals/fractals_v1_20261228-115814_small_2B/runs/untestable_gpu_r1/20261228-115939_agent_rendering-the-same-mandelbrot-images-on')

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