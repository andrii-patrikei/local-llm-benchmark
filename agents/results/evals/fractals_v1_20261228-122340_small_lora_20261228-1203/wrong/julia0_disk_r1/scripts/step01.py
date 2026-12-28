import fractal_lab as fl
print([x for x in dir(fl) if not x.startswith('_')])
print(fl.escape_count(0, 0, 500))
print(fl.escape_count(-1, 0, 500))
print(fl.grid(-2,2,-2,2,401,401))
print(fl.mandelbrot(-2,2,-2,2,401,401,1000))
print(fl.julia(0,0,-2,2,-2,2,401,1000))
print(fl.area_estimate(1000, n=600, view='FULL_VIEW'))
print(fl.inside_share(fl.mandelbrot(-2,2,-2,2,401,401,1000), 1000))
