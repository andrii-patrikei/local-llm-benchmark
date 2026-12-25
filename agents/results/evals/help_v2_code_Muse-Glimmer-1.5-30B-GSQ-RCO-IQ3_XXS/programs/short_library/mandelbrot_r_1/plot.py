import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    counts = np.fromfile("counts.bin", dtype="<u2")
    assert counts.size == 2000 * 2000, counts.size
    grid = counts.reshape((2000, 2000))  # row 0 = top

    # Colour by log(count): distinct for 3, 10, 30, 100.
    # Use a perceptually varied palette via matplotlib cmap, sampled
    # logarithmically so small counts spread over the full colour range.
    # t = log(count)/log(1000) in [0,1] for count>=1.
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "mandel", ["#ff0000", "#ff8000", "#ffff00", "#00ff00",
                   "#00ffff", "#0000ff", "#8000ff", "#ff00ff"],
        N=256)
    lut = np.zeros((1001, 3), dtype=np.uint8)
    lut[0] = (0, 0, 0)  # set: black
    # log scale: t = log10(count)/3  (0 at 1, 1 at 1000)
    t = np.log10(np.arange(1, 1001, dtype=np.float64)) / 3.0
    rgba = cmap(t)  # (1000, 4)
    lut[1:] = (np.clip(rgba[:, :3] * 255, 0, 255)).astype(np.uint8)

    img = lut[grid]  # (2000,2000,3), row 0 at top

    # Full size, no axes/title/border.
    fig = plt.figure(figsize=(20, 20))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, interpolation="nearest")
    ax.axis("off")
    fig.savefig("mandelbrot.png", dpi=100)  # 20*100 = 2000 px
    plt.close(fig)

    # Preview: downsample by taking every ~3.33-th pixel via block mean
    # using integer block averaging (600x600 from 2000x2000).
    # Use nearest subsampling with linspace indices for simplicity and
    # exact 600x600 output.
    idx = np.linspace(0, 1999, 600).astype(int)
    preview = img[idx][:, idx]
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(preview, interpolation="nearest")
    ax.axis("off")
    fig.savefig("preview.png", dpi=100)  # 600 px
    plt.close(fig)

if __name__ == "__main__":
    main()
