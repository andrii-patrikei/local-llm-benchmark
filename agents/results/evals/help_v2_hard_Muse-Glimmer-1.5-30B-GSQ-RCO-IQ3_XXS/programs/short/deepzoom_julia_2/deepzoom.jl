# Deep zoom into the Mandelbrot set with arbitrary precision (BigFloat).
# Grid: 240 columns x 160 rows, spacing s = 3e-52.
# Point (j, i): c = (x + (j-120)*s) + (y + (80-i)*s)*im, j in 0:239, i in 0:159.
# Escape count: first step k (1..5000) with |z| > 2, starting from z = 0;
# 0 if no escape within 5000 steps.

const NCOL = 240
const NROW = 160
const MAXITER = 5000
const PREC = 512
const SPACING_STR = "3e-52"

function parse_centre(path)
    setprecision(BigFloat, PREC)
    lines = readlines(path)
    xstr = split(lines[1])[2]
    ystr = split(lines[2])[2]
    cx = parse(BigFloat, xstr)
    cy = parse(BigFloat, ystr)
    s = parse(BigFloat, SPACING_STR)
    return cx, cy, s
end

function escape_count(cx, cy, s, j, i)
    # Set precision on this thread (BigFloat precision is thread-local).
    setprecision(BigFloat, PREC)
    cr = cx + (j - 120) * s
    ci = cy + (80 - i) * s
    zr = BigFloat(0)
    zi = BigFloat(0)
    four = BigFloat(4)
    for k in 1:MAXITER
        zr_new = zr * zr - zi * zi + cr
        zi_new = 2 * zr * zi + ci
        zr = zr_new
        zi = zi_new
        if zr * zr + zi * zi > four
            return k
        end
    end
    return 0
end

function compute_counts(cx, cy, s)
    # counts[j+1, i+1] (Julia arrays are column-major: first index = column).
    counts = zeros(Int, NCOL, NROW)
    Threads.@threads for j in 0:(NCOL - 1)
        for i in 0:(NROW - 1)
            counts[j + 1, i + 1] = escape_count(cx, cy, s, j, i)
        end
    end
    return counts
end

function write_counts_bin(counts, path)
    # Row after row from row 0, every row from column 0: row-major order.
    # This is the opposite of Julia's column-major storage, so iterate
    # over rows in the outer loop and columns in the inner loop.
    open(path, "w") do io
        for i in 0:(NROW - 1)
            for j in 0:(NCOL - 1)
                write(io, UInt16(counts[j + 1, i + 1]))
            end
        end
    end
end

function main()
    cx, cy, s = parse_centre("centre.txt")
    counts = compute_counts(cx, cy, s)

    inside = count(==(0), counts)
    total = sum(counts)
    nonzero = filter(!=(0), counts)
    smallest = isempty(nonzero) ? 0 : minimum(nonzero)

    write_counts_bin(counts, "counts.bin")

    json = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}"
    write("results.json", json)
end

main()
