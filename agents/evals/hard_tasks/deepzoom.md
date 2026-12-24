Make a deep zoom into the Mandelbrot set in {language}. The window is so small that ordinary numbers cannot tell its points apart.

Your file: {file}

Input file, already in your folder: centre.txt with two lines, "x ..." and "y ...". They are the middle of the window, with 60 decimal places each. Take them as exact.

{file} does this:
1. The grid has 240 columns and 160 rows. The point in column j (0 to 239) and row i (0 to 159) is c, with the real part x + (j - 120) * s and the imaginary part y + (80 - i) * s, where s = 3e-52. So the whole window is only 7.2e-50 wide.
2. For every point: z starts at 0, and every step is z = z * z + c. The count is the number of the first step after which |z| > 2. After step 1, z is c. If that does not happen in the steps 1 to 5000, the count is 0.
3. The counts have to be the true ones, as if the computer worked with endless digits. At most 1 count in 1000 may be wrong.
4. Write these files:
   - counts.bin: the counts as unsigned 16 bit integers, little endian, row after row from row 0, every row from column 0, nothing else in the file
   - results.json: {"inside": how many counts are 0, "smallest": the smallest count that is not 0, "total": the sum of all counts}
