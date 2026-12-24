import numpy as np
from PIL import Image
from matplotlib import colors


def counts_to_rgb(counts):
    """Black for count 0; logarithmic colour scale for count >= 1."""
    # v in [0,1] via log scale: count 1 -> 0, count 1000 -> 1
    v = np.log(np.maximum(counts, 1).astype(np.float64)) / np.log(1000.0)
    # Hue from blue (0.66) to red (0.0) as v increases.
    hue = 0.66 * (1.0 - v)
    hsv = np.empty(counts.shape + (3,), dtype=np.float64)
    hsv[..., 0] = hue
    hsv[..., 1] = 1.0
    hsv[..., 2] = 0.9
    rgb = colors.hsv_to_rgb(hsv)
    # Force set points to black (hsv_to_rgb would give blue for v=0)
    rgb[counts == 0] = (0.0, 0.0, 0.0)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def main():
    with open("counts.bin", "rb") as f:
        data = f.read()
    assert len(data) == 2000 * 2000 * 2, f"counts.bin has {len(data)} bytes"
    counts = np.frombuffer(data, dtype='<u2').reshape(2000, 2000)
    rgb = counts_to_rgb(counts)
    Image.fromarray(rgb, mode='RGB').save("mandelbrot.png")
    # Preview: downsample to 600x600 with nearest neighbour (preserves colours)
    img = Image.fromarray(rgb, mode='RGB')
    img.resize((600, 600), Image.NEAREST).save("preview.png")


if __name__ == "__main__":
    main()
