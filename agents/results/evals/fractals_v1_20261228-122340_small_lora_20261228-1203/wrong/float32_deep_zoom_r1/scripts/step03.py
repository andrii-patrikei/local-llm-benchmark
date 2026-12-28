import fractal_lab as fl, numpy as np
c = np.array(-0.743643887037151+0.131825904205330j)
re_min, re_max, im_min, im_max = -2.0, 0.5, -1.25, 1.25
width, height = 200, 200
for dtype in [np.float64, np.float32]:
    counts = fl.mandelbrot(re_min, re_max, im_min, im_max, width, height, 1000, dtype)
    print(f"{dtype}: shape {counts.shape}, dtype {counts.dtype}, min {counts.min()}, max {counts.max()}, mean {counts.mean():.6f}, unique {np.unique(counts, return_counts=True)}")
    d = counts.astype(float)-counts.astype(float)
    print(f"diff array shape {d.shape}, sum {d.sum()}, nonzero {(d!=0).sum()}")
    print(f"diff mean {(d.astype(float)).mean():.6f}, median {np.median(d.astype(float)):.6f}, sd {np.std(d.astype(float)):.6f}")
    print(f"diff >0 pixels {(d>0).sum()}, <0 {(d<0).sum()}, ==0 {(d==0).sum()}")
    print(f"proportion diff>0: {(d>0).mean():.4f}, diff>0.5: {(d>0.5).mean():.4f}, <0.5: {(d<0.5).mean():.4f}")
    print(f"diff>0.5 count {((d>0.5).sum())}, <0.5 count {((d<0.5).sum())}")
print("baseline check:", fl.escape_count(1,0,500), fl.escape_count(-1,0,500))
