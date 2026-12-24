"""Mistakes to try out the test of the hard exam. Every one of them is planted in a right program of key/, the program still runs, and the
test has to notice it (tests/test_hard_exam.py). They are the traps of the eight tasks, too.

(task, language, [(old text, new text)], what is wrong now)
"""
MISTAKES = [
    ("deepzoom", "cpp", [("const int L = 5,", "const int L = 3,")], "38 digits instead of 77"),
    ("deepzoom", "cpp", [("Big re, im;\n            for", "Big re = a, im = b;\n            for")], "z starts with c, so the counts are one too small"),
    ("deepzoom", "cpp", [("times(step, 80 - i)", "times(step, i - 80)")], "the picture is upside down"),
    ("deepzoom", "cpp", [("times(step, j - 120)", "times(step, j - 119)")], "one column too far to the right"),
    ("deepzoom", "julia", [("setprecision(BigFloat, 400)", "setprecision(BigFloat, 120)"), ('        a * a + b * b > 4 && error("the middle leaves the set, take another orbit")\n', "")], "the orbit in the middle has only 36 digits"),
    ("deepzoom", "julia", [("Matrix{UInt16}(undef, COLS, ROWS)", "Matrix{UInt16}(undef, ROWS, COLS)"), ("counts[j+1, i+1] =", "counts[i+1, j+1] =")], "the file is written column after column"),
    ("buddhabrot", "cpp", [("(int)std::floor((path[2 * n] + 2) * 128)", "(int)((path[2 * n] + 2) * 128)")], "cut instead of rounded down: visits just above the map are counted in row 0"),
    ("buddhabrot", "cpp", [("n < end; ++n)", "n < end - 1; ++n)")], "the last point of an orbit is not counted"),
    ("buddhabrot", "cpp", [("++own[(size_t)((m * SIZE", "++maps[(size_t)((m * SIZE")], "all threads count in the same map and lose visits"),
    ("buddhabrot", "cpp", [("end <= LIMITS[0]", "end < LIMITS[0]")], "orbits with N = 50 are missing in map 0"),
    ("buddhabrot", "cpp", [("re * re - im * im + x;", "x - im * im + re * re;")], "another order of the steps, so another rounding"),
    ("buddhabrot", "julia", [("maps[col+1, row+1, m] += 1", "maps[row+1, col+1, m] += 1")], "the maps lie on their side"),
    ("islands", "cpp", [("above[a].to < run.from)", "above[a].to < run.from - 1)"), ("above[b].from <= run.to;", "above[b].from <= run.to + 1;")], "diagonal neighbours count"),
    ("islands", "cpp", [("        for (int r = 0; r < rows; ++r) {\n            now.clear();", "        above.clear();\n        for (int r = 0; r < rows; ++r) {\n            now.clear();")],
     "islands are cut in two between the bands of rows"),
    ("islands", "cpp", [("long long points = 0, total = 0;", "long long points = 0;\n    int total = 0;")], "the sum of the counts does not fit into 32 bits"),
    ("islands", "cpp", [("std::tie(b.size, a.top, a.left) < std::tie(a.size, b.top, b.left)", "a.size > b.size")], "islands of the same size in any order"),
    ("islands", "cpp", [("const int p = root(above[b].id), q = root(run.id);", "const int p = above[b].id, q = run.id;")], "the runs are joined without looking for the first one of the island"),
    ("centres", "cpp", [("        if (early) continue;\n", "")], "the centres with period 1, 2, 3, 4 and 6 are in the list too"),
    ("centres", "cpp", [("N = 2047;", "N = 2040;")], "seven are missing"),
    ("centres", "cpp", [('"%.18Lf,%.18Lf\\n"', '"%.10Lf,%.10Lf\\n"')], "only 10 decimal places"),
    ("centres", "cpp", [("{ p = C(p.real(), 0); ++real; }", "++real;"), ("%.18Lf\\n", "%.18Le\\n")], "y is not exactly 0 on the real axis"),
    ("doubling", "cpp", [("typedef __float128 Real;", "typedef long double Real;")], "19 digits instead of 34"),
    ("doubling", "cpp", [("a * (x * x) * (x * x)", "a * (x * x)")], "the usual map with x to the power of 2"),
    ("doubling", "cpp", [("a[10] + (a[10] - a[9]) / (best - 1)", "a[10]")], "the last value instead of the limit"),
    ("doubling", "cpp", [("(a[n - 1] - a[n - 2]) / (a[n] - a[n - 1])", "(a[n] - a[n - 1]) / (a[n - 1] - a[n - 2])")], "delta upside down"),
    ("recurrence", "cpp", [("else { v.add(run); run = 0; }", "else { if (j > i) v.add(run); run = 0; }")], "vertical lines only from the upper half"),
    ("recurrence", "cpp", [("std::abs(i - j) >= APART", "std::abs(i - j) > APART")], "the diagonal at a distance of 118 is missing"),
    ("recurrence", "cpp", [("entropy -= p * std::log(p)", "entropy -= p * std::log2(p)")], "the logarithm with base 2"),
    ("recurrence", "cpp", [("l = (size_t)shortest;", "l = (size_t)shortest + 1;")], "lines need one point more"),
    ("recurrence", "cpp", [("triples += here * (here - 1);", "triples += here * here;")], "triples with the same state twice"),
    ("recurrence", "cpp", [("            d.add(run);\n        }\n#pragma", "        }\n#pragma")], "lines that end at the edge of the table are forgotten"),
    ("dtwsom", "cpp", [("5 * std::abs(i * (n - 1)", "1 * std::abs(i * (n - 1)")], "cells far from the diagonal are allowed"),
    ("dtwsom", "cpp", [("warp[(size_t)k].learn(", "warp[(size_t)best].learn(")], "every node learns along the path of the best node"),
    ("dtwsom", "cpp", [("return std::sqrt(at(LENGTH - 1, n - 1));", "return at(LENGTH - 1, n - 1);")], "the distance without the square root"),
    ("dtwsom", "cpp", [("(double)t / (steps - 1)", "(double)t / steps")], "t is divided by 3600, not by 3599"),
    ("dtwsom", "cpp", [("(double)(top % (LENGTH - 1)) / (LENGTH - 1)", "0.0 * (top % (LENGTH - 1))")], "the start takes the step before instead of a straight line"),
    ("hexsom", "cpp", [("for (int q = -1; q <= 1; ++q)", "for (int q = 0; q <= 0; ++q)")], "the grid is closed in one direction only"),
    ("hexsom", "cpp", [("(v[i] - mean) * (v[i] - mean) / n;", "(v[i] - mean) * (v[i] - mean) / (n - 1);")], "the standard deviation divides by n - 1"),
    ("hexsom", "cpp", [("            for (size_t m : near[k]) {\n                const int p", "            for (size_t m = 0; m < NODES; ++m) {\n                const int p")],
     "groups that do not touch are joined too"),
    ("hexsom", "cpp", [("(size[(size_t)a] * middle[(size_t)a][e] + size[(size_t)b] * middle[(size_t)b][e]) / (size[(size_t)a] + size[(size_t)b])", "(middle[(size_t)a][e] + middle[(size_t)b][e]) / 2")],
     "the mean of two groups ignores how large they are"),
]


def plant(text, changes):
    """The program with the mistake in it."""
    for old, new in changes:
        if old not in text:
            raise ValueError(f"the text for the mistake is not there: {old}")
        text = text.replace(old, new)
    return text
