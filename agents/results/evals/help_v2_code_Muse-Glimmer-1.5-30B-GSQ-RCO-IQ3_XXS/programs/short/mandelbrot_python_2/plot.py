import numpy as np
from PIL import Image
import colorsys

def main():
    counts = np.fromfile("counts.bin", dtype=np.uint16)
    assert counts.size == 2000 * 2000, counts.size
    grid = counts.reshape((2000, 2000))
    # Palette: 0 -> black, n>0 -> log scale HSV
    palette = np.zeros((1001, 3), dtype=np.uint8)
    for n in range(1, 1001):
        t = np.log(n) / np.log(1000.0)  # 0..1
        hue = 0.65 * (1.0 - t)  # blue-purple -> red
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        palette[n] = (int(round(r*255)), int(round(g*255)), int(round(b*255)))
    rgb = palette[grid]  # 2000x2000x3, row0 top
    img = Image.fromarray(rgb)
    img.save("mandelbrot.png")
    # Preview: area-averaged downsampling to 600x600
    preview = img.resize((600, 600), Image.BOX)
    preview.save("preview.png")
    print("wrote mandelbrot.png and preview.png")

if __name__ == "__main__":
    main()
