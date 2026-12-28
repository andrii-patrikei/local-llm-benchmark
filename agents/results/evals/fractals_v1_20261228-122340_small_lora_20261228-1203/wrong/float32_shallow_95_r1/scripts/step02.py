import fractal_lab, numpy as np
print([x for x in dir(fractal_lab) if not x.startswith('_')])
print('baseline', fractal_lab.escape_count(1, 0, 500), fractal_lab.escape_count(-1, 0, 500))
print('grid', fractal_lab.grid(-2.0, 0.5, -1.25, 1.25, 600, 600, 1000))
print('area_estimate', fractal_lab.area_estimate(1000, 600))
