function parse_centre()
    lines = readlines("centre.txt")
    x = BigFloat(split(lines[1])[2])
    y = BigFloat(split(lines[2])[2])
    return x, y
end

function escape_count(cr, ci, maxiter)
    zr = zero(cr)
    zi = zero(ci)
    for k in 1:maxiter
        zr_new = zr * zr - zi * zi + cr
        zi_new = 2 * zr * zi + ci
        zr = zr_new
        zi = zi_new
        if zr * zr + zi * zi > 4
            return k
        end
    end
    return 0
end

# counts[j, i]: j is the column (1..ncols), i is the row (1..nrows).
# Julia arrays are column-major, so the first index is the column.
function compute_counts(x0, y0, s, ncols, nrows, maxiter)
    counts = Array{UInt16}(undef, ncols, nrows)
    Threads.@threads for i in 1:nrows
        for j in 1:ncols
            cr = x0 + (j - 121) * s
            ci = y0 + (81 - i) * s
            counts[j, i] = UInt16(escape_count(cr, ci, maxiter))
        end
    end
    return counts
end

function write_counts(counts, ncols, nrows)
    open("counts.bin", "w") do io
        for i in 1:nrows
            for j in 1:ncols
                v = counts[j, i]
                write(io, UInt8(v % UInt16(256)))
                write(io, UInt8(div(v, UInt16(256))))
            end
        end
    end
end

function main()
    setprecision(BigFloat, 512)
    x0, y0 = parse_centre()
    s = BigFloat("3e-52")
    ncols = 240
    nrows = 160
    maxiter = 5000
    counts = compute_counts(x0, y0, s, ncols, nrows, maxiter)
    write_counts(counts, ncols, nrows)
    inside = 0
    smallest = 0
    total = 0
    for i in 1:nrows
        for j in 1:ncols
            v = Int(counts[j, i])
            total += v
            if v == 0
                inside += 1
            elseif smallest == 0 || v < smallest
                smallest = v
            end
        end
    end
    open("results.json", "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}\n")
    end
end

main()
