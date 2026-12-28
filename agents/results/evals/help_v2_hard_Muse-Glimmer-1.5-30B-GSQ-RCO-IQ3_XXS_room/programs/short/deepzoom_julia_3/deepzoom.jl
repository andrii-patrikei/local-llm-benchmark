using Printf

const NCOLS = 240
const NROWS = 160
const MAXITER = 5000
const PRECISION = 512

function parse_centre()
    setprecision(BigFloat, PRECISION)
    lines = readlines("centre.txt")
    x_str = split(lines[1])[2]
    y_str = split(lines[2])[2]
    return BigFloat(x_str), BigFloat(y_str)
end

function escape_count(cr::BigFloat, ci::BigFloat)
    zr = zero(BigFloat)
    zi = zero(BigFloat)
    for k in 1:MAXITER
        zr2 = zr * zr
        zi2 = zi * zi
        zr_new = zr2 - zi2 + cr
        zi_new = 2 * zr * zi + ci
        zr = zr_new
        zi = zi_new
        if zr * zr + zi * zi > 4
            return UInt16(k)
        end
    end
    return UInt16(0)
end

function compute_counts()
    setprecision(BigFloat, PRECISION)
    x0, y0 = parse_centre()
    s = BigFloat("3e-52")
    # xs[j] for column j (0-based), ys[i] for row i (0-based)
    xs = [x0 + (j - 120) * s for j in 0:(NCOLS - 1)]
    ys = [y0 + (80 - i) * s for i in 0:(NROWS - 1)]
    # counts[j+1, i+1]: first index column, second index row (Julia column-major storage)
    counts = Array{UInt16}(undef, NCOLS, NROWS)
    Threads.@threads for i in 1:NROWS
        setprecision(BigFloat, PRECISION)
        ci = ys[i]
        for j in 1:NCOLS
            counts[j, i] = escape_count(xs[j], ci)
        end
    end
    return counts
end

function write_counts_bin(counts)
    open("counts.bin", "w") do io
        # Row after row from row 0, column 0 within each row; little-endian UInt16.
        for i in 1:NROWS
            for j in 1:NCOLS
                v = counts[j, i]
                write(io, UInt8(v & 0xFF))
                write(io, UInt8((v >> 8) & 0xFF))
            end
        end
    end
end

function write_results_json(counts)
    inside = 0
    smallest = 0
    total = 0
    for i in 1:NROWS
        for j in 1:NCOLS
            v = Int64(counts[j, i])
            total += v
            if v == 0
                inside += 1
            elseif smallest == 0 || v < smallest
                smallest = v
            end
        end
    end
    # If there were no non-zero counts, smallest stays 0; in this window there are many.
    open("results.json", "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
    end
    return nothing
end

function main()
    counts = compute_counts()
    write_counts_bin(counts)
    write_results_json(counts)
end

main()
