import fractal_lab as fl, numpy as np
print("baselines")
print("c=0", fl.escape_count(0,0,500), fl.escape_count(0,0,1000))
print("c=-1", fl.escape_count(-1,0,500))
print("c=1", fl.escape_count(1,0,500))
print("c=2", fl.escape_count(2,0,500))
print("grid", fl.grid(-2,0.5,-1.25,1.25,11,11,np.float64))
print("area_estimate", fl.area_estimate(1000))
