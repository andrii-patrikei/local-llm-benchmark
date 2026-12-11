
# analyze.py BIN W H MAXITER out.png [preview.png]
# Prints area estimate, then saves a 16-bit->RGB PNG colored by escape iteration.
import sys, numpy as np
from PIL import Image

bin_path, W, H, maxiter, out_png = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
preview = sys.argv[6] if len(sys.argv) > 6 else None

a = np.fromfile(bin_path, dtype=np.uint16)
assert a.size == W * H, f"size mismatch {a.size} vs {W*H}"
a = a.reshape(H, W)  # row 0 = y = -1.25 (top? we map row 0 -> ymin; flip so ymin at bottom visually)
img = a[::-1, :]     # display with +y up: flip vertically

n_in = int((img == 0).sum())
total = img.size
xmin, xmax, ymin, ymax = -2.0, 0.5, -1.25, 1.25
area_est = n_in / total * (xmax - xmin) * (ymax - ymin)
print(f"pixels in set (never escaped): {n_in}/{total}")
print(f"area estimate: {area_est:.4f}  (true ~ 1.5066, diff {area_est-1.5066:+.4f})")

# log-scaled palette
t = np.where(img > 0, np.log1p(img.astype(np.float64)) / np.log1p(maxiter), 0.0)
stops = [(0.00, (0, 0, 4)), (0.20, (30, 0, 80)), (0.40, (0, 90, 200)),
         (0.60, (0, 200, 220)), (0.80, (250, 220, 60)), (1.00, (255, 255, 255))]
ts = np.array([s[0] for s in stops]); cs = np.array([s[1] for s in stops], dtype=np.float64)
rgb = np.zeros((*t.shape, 3), dtype=np.uint8)
for ch in range(3):
    rgb[:, :, ch] = np.interp(t, ts, cs[:, ch]).astype(np.uint8)
# inside set -> pure black
rgb[img == 0] = 0
Image.fromarray(rgb).save(out_png)
print(f"saved {out_png}")
if preview:
    Image.fromarray(rgb).resize((500, 500), Image.LANCZOS).save(preview)
    print(f"saved {preview}")
