function parse_centre()
    lines = readlines("centre.txt")
    x_str = split(lines[1], " ")[2]
    y_str = split(lines[2], " ")[2]
    return BigFloat(x_str), BigFloat(y_str)
end

function escape_count(cx, cy)
    zr = zero(BigFloat)
    zi = zero(BigFloat)
    for n in 1:5000
        zr2 = zr * zr - zi * zi + cx
        zi2 = 2 * zr * zi + cy
        zr = zr2
        zi = zi2
        if zr * zr + zi * zi > 4
            return UInt16(n)
        end
    end
    return UInt16(0)
end

function compute_counts(precision)
    setprecision(BigFloat, precision)
    x0, y0 = parse_centre()
    s = BigFloat("3e-52")
    xs = [x0 + (j - 120) * s for j in 0:239]
    ys = [y0 + (80 - i) * s for i in 0:159]
    # counts[i, j]: i is row 0..159 (stored as 1..160), j is column 0..239.
    counts = Array{UInt16}(undef, 160, 240)
    Threads.@threads for i in 1:160
        for j in 1:240
            counts[i, j] = escape_count(xs[j], ys[i])
        end
    end
    return counts
end

function write_counts_file(counts)
    open("counts.bin", "w") do io
        # Row after row (i = 0..159), column after column (j = 0..239).
        # Explicit little-endian bytes, independent of array storage order.
        for i in 1:160
            for j in 1:240
                v = counts[i, j]
                write(io, UInt8(v & 0xff))
                write(io, UInt8(v >> 8))
            end
        end
    end
end

function write_results_file(counts)
    inside = 0
    smallest = 0
    total = 0
    for i in 1:160
        for j in 1:240
            v = Int(counts[i, j])
            total += v
            if v == 0
                inside += 1
            elseif smallest == 0 || v < smallest
                smallest = v
            end
        end
    end
    text = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}"
    write("results.json", text)
end

function main()
    counts = compute_counts(1024)
    write_counts_file(counts)
    write_results_file(counts)
end

main()
