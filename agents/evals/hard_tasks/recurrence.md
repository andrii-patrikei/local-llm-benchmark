Work out how a signal comes back to places where it has been before (a recurrence analysis) in {language}.

Your file: {file}

Input file, already in your folder: signal.csv, header value, then 20000 whole numbers, one measurement after the other. Call them s[0] to s[19999].

{file} does this:
1. State i is (s[i], s[i + 25], s[i + 50]) for i = 0 to 19949, so there are 19950 states. The distance of two states is the largest of the three absolute differences.
2. States i and j meet if their distance is at most 1400 and |i - j| is at least 118. The table R has 19950 rows and columns: R[i][j] is 1 if i and j meet, otherwise 0. All numbers below are about the whole table, with both halves.
3. ones is the number of ones in R. rate is ones divided by the number of cells with |i - j| >= 118.
4. A diagonal line is a run of ones R[i][j], R[i+1][j+1], R[i+2][j+2], ... that cannot be made longer at either end. The edge of the table ends it too. Take all diagonal lines with at least 20 ones:
   - determinism: the number of ones on these lines, divided by ones
   - diagonal_mean and diagonal_max: the mean and the largest length of these lines
   - entropy: the sum of -p * ln(p) over all lengths that occur, where p is the share of these lines that have this length
5. A vertical line is a run of ones in one column, R[i][j], R[i+1][j], R[i+2][j], ... that cannot be made longer at either end. Take all vertical lines with at least 5 ones:
   - laminarity: the number of ones on these lines, divided by ones
   - vertical_mean and vertical_max: the mean and the largest length of these lines
6. transitivity: take all ordered triples of three different states (i, j, k) where i meets j and i meets k. transitivity is the share of them in which j meets k as well.
7. Write results.json: {"ones": ..., "rate": ..., "determinism": ..., "diagonal_mean": ..., "diagonal_max": ..., "entropy": ..., "laminarity": ..., "vertical_mean": ..., "vertical_max": ..., "transitivity": ...}, with at least 12 significant digits
