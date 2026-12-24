Find the centres of all parts of the Mandelbrot set with period 12 in {language}.

Your file: {file}

{file} does this:
1. z0 = 0 and z(n) = z(n-1) * z(n-1) + c. Find every complex number c for which z12 = 0 and none of z1 to z11 is 0. Not one of them may be missing, and none may be in the list twice.
2. Every real and every imaginary part may be off by at most 1e-13.
3. Write these files:
   - centres.csv: header x,y, then one line for every c with its real and its imaginary part, at least 15 decimal places, in any order. If c lies on the real axis, y is exactly 0
   - results.json: {"centres": how many there are, "real": how many of them lie on the real axis}
