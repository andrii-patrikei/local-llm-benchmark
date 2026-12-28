import fractal_lab, numpy as np
print("baselines:", fractal_lab.escape_count(0,0,500), fractal_lab.escape_count(-1,0,500))
print("grid", fractal_lab.grid(-2,0.5,-1.25,1.25,300,300))
print("area 1000:", fractal_lab.area_estimate(1000))
print("area 100:", fractal_lab.area_estimate(100))
