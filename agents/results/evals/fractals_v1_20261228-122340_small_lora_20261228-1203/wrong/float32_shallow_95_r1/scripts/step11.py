import fractal_lab, numpy as np
def grid2(re_min, re_max, im_min, im_max, width, height, dtype=np.float64):
    xs = np.linspace(re_min, re_max, width, dtype)
    ys = np.linspace(im_min, im_max, height, dtype)
    return np.meshgrid(xs, ys)
print('grid2', grid2(-2.0,0.5,-1.25,1.25,600,600))
print('baseline', fractal_lab.escape_count(1,0,500), fractal_lab.escape_count(-1,0,500))
for c in [0, -1, 1, 2]:
    print(f'c={c} count', grid2(float(c).real, float(c).imag, -2.0, 0.5, -1.25, 1.25, 500))
# check z0=0 escapes
print('z0=0 escapes at n', grid2(0j,0j,-2.0,0.5,-1.25,1.25,500)[:10])
