import fractal_lab, numpy as np
def grid2(re_min, re_max, im_min, im_max, width, height, dtype=np.float64):
    xs = np.linspace(re_min, re_max, width, dtype)
    ys = np.linspace(im_min, im_max, height, dtype)
    return np.meshgrid(xs, ys)
print('grid2', grid2(-2.0,0.5,-1.25,1.25,600,600))

# per-pixel Mandelbrot/julia via grid2 (60000 max_iter)
def mandelbrot_grid(re, im, max_iter):
    out = np.full((im.shape[0], re.shape[1]), max_iter, dtype=np.int32)
    z = np.zeros((im.shape[0], re.shape[1]), dtype=complex)
    for n in range(1, max_iter+1):
        z = z*z + re
        out = (z.real*z.real + z.imag*z.imag) > 4.0
        out[out] = n
    return out
def julia_grid(c, re, im, max_iter):
    out = np.full((im.shape[0], re.shape[1]), max_iter, dtype=np.int32)
    z = np.zeros((im.shape[0], re.shape[1]), dtype=complex)
    for n in range(1, max_iter+1):
        z = z*z + c
        out = (z.real*z.real + z.imag*z.imag) > 4.0
        out[out] = n
    return out
print('mandelbrot 200x200', mandelbrot_grid(grid2(-2.0,0.5,-1.25,1.25,200,200), np.zeros((200,200)), 500))
print('julia 200x200', julia_grid(0j, grid2(-2.0,0.5,-1.25,1.25,200,200), np.zeros((200,200)), 500))
