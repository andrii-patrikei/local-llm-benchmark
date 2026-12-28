import fractal_lab as fl
print("baselines:", fl.escape_count(1,0,500), fl.escape_count(-1,0,500))
print("grid:", fl.grid(-2.0,0.5,-1.25,1.25,600,600))
print("c0:", fl.escape_count(0.0,0.0,1000))
print("c0.26:", fl.escape_count(0.26,0.0,1000))
print("c0.26 decimal:", fl.escape_count_decimal("0.26",0.0,1000))
print("julia c0.26:", fl.julia(0.26,0.0,-2.0,0.5,-1.25,1.25,600,1000))
print("inside_share counts:", fl.inside_share(fl.mandelbrot(-2.0,0.5,-1.25,1.25,600,600,1000),1000))
print("area_estimate:", fl.area_estimate(1000,600))
