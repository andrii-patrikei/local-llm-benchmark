import fractal_lab as fl, numpy as np
for w in [100, 200, 400]:
    for dtype in [np.float64, np.float32]:
        counts = fl.mandelbrot(-2.0, 0.5, -1.25, 1.25, w, w, 1000, dtype)
        d = counts.astype(float)-counts.astype(float)
        print(f"{w}x{w} {dtype}: diff sum {d.sum()}, nonzero {(d!=0).sum()}, mean {(d.astype(float)).mean():.6f}, prop>0 {(d>0).mean():.4f}")
