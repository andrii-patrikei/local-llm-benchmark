import numpy as np
from PIL import Image
from matplotlib.colors import hsv_to_rgb


def make_image(counts):
    """Logarithmic colour scale: set -> black, others by log(count).
    Done in row blocks to keep memory low."""
    img = np.zeros((counts.shape[0], counts.shape[1], 3), dtype=np.uint8)
    for start in range(0, counts.shape[0], 250):
        block = counts[start:start + 250]
        mask = block > 0
        t = np.zeros(block.shape, dtype=np.float32)
        t[mask] = np.log(block[mask].astype(np.float32)) / np.log(1000.0)
        hue = (270.0 - 270.0 * t) / 360.0
        hsv = np.stack([hue, np.ones_like(hue), np.ones_like(hue)], axis=-1)
        rgb = hsv_to_rgb(hsv)
        rgb[~mask] = 0.0  # set: black
        img[start:start + 250] = (rgb * 255.0).astype(np.uint8)
    return img


def main():
    counts = np.fromfile("counts.bin", dtype="<u2").reshape(2000, 2000)
    img = make_image(counts)
    Image.fromarray(img).save("mandelbrot.png")
    Image.fromarray(img).resize((600, 600), Image.BILINEAR).save("preview.png")


if __name__ == "__main__":
    main()
