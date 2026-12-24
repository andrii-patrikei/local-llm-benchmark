Work out the three maps of a Buddhabrot in {language}: where do the points go before they leave?

Your file: {file}

{file} does this:
1. The starting points are c = x + y * i with x = -2 + (j + 0.5) / 512 for j = 0 to 2047, and y = (k + 0.5) / 512 for k = -1024 to 1023. These are 4194304 points.
2. The orbit of c is z1, z2, z3, ... with z0 = 0 and z(n) = z(n-1) * z(n-1) + c. N is the first n with |z(n)| > 2. Look for it in n = 1 to 5000. A point without such an N counts nowhere.
3. Work in double precision and exactly in this order, because long orbits are chaotic, and another rounding leads to another orbit:
   new_re = re * re - im * im + x and new_im = 2 * re * im + y (both from the old re and the old im), and |z| > 2 means new_re * new_re + new_im * new_im > 4
4. An orbit with an N visits z1, z2, ..., zN: the last one counts too, z0 does not. The visit at z belongs to row floor((re + 2) * 128) and column floor((im + 1.5625) * 128), so the real part runs from top to bottom. The map has the rows 0 to 399 and the columns 0 to 399. Visits outside of it are left out.
5. There are three maps: map 0 has the visits of all orbits with N <= 50, map 1 of all with N <= 500, map 2 of all with N <= 5000. So an orbit with N = 30 is in all three.
6. Write these files:
   - maps.bin: map 0, then map 1, then map 2, each row after row from row 0, every row from column 0, as unsigned 32 bit integers, little endian, nothing else in the file
   - results.json: {"starts": [...], "visits": [...], "largest": [...]}, each a list of three whole numbers for map 0, 1 and 2: how many starting points belong to the map, the sum of all its numbers, its largest number

All numbers have to be exactly right, every time the program runs.
