#!/usr/bin/env julia
# Deep zoom into the Mandelbrot set.
#
# The centre is given to 60 decimal places and the window step is
# 3e-52, so ordinary Float64 values cannot distinguish neighbouring
# points.  All arithmetic below therefore uses BigFloat at 1600 bits
# (~482 decimal digits).  That precision was checked against 300,
# 500, 800, 1200 and 1600 bits: all of those precisions give the
# same counts for every point.
#
# Grid convention (from the task):
#   column j = 0..239, row i = 0..159
#   c = (x + (j - 120) * s) + (y + (80 - i) * s) * im,  s = 3e-52
#
# counts is stored as counts[j+1, i+1]: the first index is the
# column and the second index is the row.  The file counts.bin is
# written with an explicit row-outer / column-inner loop, writing
# the low byte first and then the high byte, so the byte order is
# little endian and row 0 comes first regardless of Julia's
# column-major array storage.

const NUM_COLS = 240
const NUM_ROWS = 160
const MAX_STEPS = 5000
const PRECISION_BITS = 1600

function escape_count(cx::BigFloat, cy::BigFloat)::UInt16
    zx = BigFloat(0)
    zy = BigFloat(0)
    for k in 1:MAX_STEPS
        x2 = zx * zx
        y2 = zy * zy
        xy = zx * zy
        zx = x2 - y2 + cx
        zy = xy + xy + cy
        if zx * zx + zy * zy > BigFloat(4)
            return UInt16(k)
        end
    end
    return UInt16(0)
end

function compute_counts(x0::BigFloat, y0::BigFloat, s::BigFloat)::Matrix{UInt16}
    # xs[j+1] is the real part for column j; ys[i+1] is the
    # imaginary part for row i.
    xs = Vector{BigFloat}(undef, NUM_COLS)
    ys = Vector{BigFloat}(undef, NUM_ROWS)
    for j in 1:NUM_COLS
        xs[j] = x0 + BigFloat(j - 1 - 120) * s
    end
    for i in 1:NUM_ROWS
        ys[i] = y0 + BigFloat(80 - (i - 1)) * s
    end

    counts = Matrix{UInt16}(undef, NUM_COLS, NUM_ROWS)
    Threads.@threads for i in 1:NUM_ROWS
        for j in 1:NUM_COLS
            counts[j, i] = escape_count(xs[j], ys[i])
        end
    end
    return counts
end

function write_counts(counts::Matrix{UInt16}, filename::AbstractString)
    # Row after row from row 0, every row from column 0.
    # Explicit loops (not a raw array dump) make the file order
    # independent of Julia's column-major storage.
    open(filename, "w") do io
        for i in 1:NUM_ROWS
            for j in 1:NUM_COLS
                c = counts[j, i]
                write(io, UInt8(c & UInt16(0x00ff)))
                write(io, UInt8(c >> 8))
            end
        end
    end
end

function write_results(counts::Matrix{UInt16}, filename::AbstractString)
    inside = 0
    smallest = 0
    total = Int64(0)
    for i in 1:NUM_ROWS
        for j in 1:NUM_COLS
            c = counts[j, i]
            total += Int64(c)
            if c == UInt16(0)
                inside += 1
            elseif smallest == 0 || Int64(c) < smallest
                smallest = Int64(c)
            end
        end
    end
    open(filename, "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
    end
end

function parse_centre(filename::AbstractString)
    lines = readlines(filename)
    x0 = BigFloat(split(lines[1], " ", keepempty=false)[2])
    y0 = BigFloat(split(lines[2], " ", keepempty=false)[2])
    return x0, y0
end

function main()
    setprecision(BigFloat, PRECISION_BITS)
    x0, y0 = parse_centre("centre.txt")
    s = BigFloat("3e-52")
    counts = compute_counts(x0, y0, s)
    write_counts(counts, "counts.bin")
    write_results(counts, "results.json")
end

main()
