setprecision(BigFloat, 512)

const NCOLS = 240
const NROWS = 160
const MAXITER = 5000
const STEP = BigFloat(3) * 10^(-52)

function parse_centre(path)
    lines = readlines(path)
    x = parse(BigFloat, split(lines[1], " ")[2])
    y = parse(BigFloat, split(lines[2], " ")[2])
    return x, y
end

function escape_count(c_re, c_im)
    zr = BigFloat(0)
    zi = BigFloat(0)
    for k in 1:MAXITER
        zr_new = zr * zr - zi * zi + c_re
        zi_new = 2 * zr * zi + c_im
        zr = zr_new
        zi = zi_new
        if zr * zr + zi * zi > 4
            return UInt16(k)
        end
    end
    return UInt16(0)
end

function compute_counts(cx, cy)
    # xs indexed by column j+1, ys indexed by row i+1.
    # Julia stores arrays column by column; indexing here is
    # counts[column, row], and writing iterates rows then columns.
    xs = Vector{BigFloat}(undef, NCOLS)
    ys = Vector{BigFloat}(undef, NROWS)
    for j in 0:(NCOLS - 1)
        xs[j + 1] = cx + (j - 120) * STEP
    end
    for i in 0:(NROWS - 1)
        ys[i + 1] = cy + (80 - i) * STEP
    end
    counts = Matrix{UInt16}(undef, NCOLS, NROWS)
    Threads.@threads for i in 1:NROWS
        for j in 1:NCOLS
            counts[j, i] = escape_count(xs[j], ys[i])
        end
    end
    return counts
end

function write_counts_bin(counts, path)
    open(path, "w") do io
        # Row after row from row 0, every row from column 0.
        # Write each UInt16 explicitly little-endian.
        for i in 1:NROWS
            for j in 1:NCOLS
                v = counts[j, i]
                write(io, UInt8(v & 0xff))
                write(io, UInt8((v >> 8) & 0xff))
            end
        end
    end
end

function write_results_json(counts, path)
    inside = 0
    smallest = nothing
    total = 0
    for i in 1:NROWS
        for j in 1:NCOLS
            v = Int(counts[j, i])
            total += v
            if v == 0
                inside += 1
            elseif smallest === nothing || v < smallest
                smallest = v
            end
        end
    end
    if smallest === nothing
        smallest = 0
    end
    text = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}"
    write(path, text)
end

function main()
    cx, cy = parse_centre("centre.txt")
    counts = compute_counts(cx, cy)
    write_counts_bin(counts, "counts.bin")
    write_results_json(counts, "results.json")
end

main()
