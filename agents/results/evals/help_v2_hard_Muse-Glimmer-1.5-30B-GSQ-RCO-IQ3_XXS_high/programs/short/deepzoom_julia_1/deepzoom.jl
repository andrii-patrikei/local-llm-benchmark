function parse_centre(path)
    lines = readlines(path)
    parts_x = split(strip(lines[1]))
    parts_y = split(strip(lines[2]))
    cx = BigFloat(parts_x[2])
    cy = BigFloat(parts_y[2])
    return cx, cy
end

function escape_count(cx, cy)
    # z starts at 0.  x2, y2 and xy hold the squares and product
    # of the previous z, so each step needs only three BigFloat
    # multiplications (for the new z) instead of five.
    x2 = zero(cx)
    y2 = zero(cx)
    xy = zero(cx)
    four = BigFloat(4)
    for n in 1:5000
        nx = x2 - y2 + cx
        ny = xy + xy + cy
        nx2 = nx * nx
        ny2 = ny * ny
        if nx2 + ny2 > four
            return n
        end
        xy = nx * ny
        x2 = nx2
        y2 = ny2
    end
    return 0
end

function compute_counts(xs, ys)
    counts = Array{UInt16}(undef, 160, 240)
    Threads.@threads for i in 1:160
        cy = ys[i]
        for j in 1:240
            counts[i, j] = UInt16(escape_count(xs[j], cy))
        end
    end
    return counts
end

function write_counts(path, counts)
    open(path, "w") do io
        # Rows first (row 0 to row 159), then columns within a row.
        # Julia arrays are stored column by column, but indexing
        # counts[i, j] is by (row, column); the explicit loops below
        # write the file in row-major order regardless of storage.
        # Each value is written byte by byte, low byte first,
        # so the file is little-endian on any machine.
        for i in 1:size(counts, 1)
            for j in 1:size(counts, 2)
                v = counts[i, j]
                write(io, UInt8(v & 0xFF))
                write(io, UInt8((v >> 8) & 0xFF))
            end
        end
    end
end

function compute_stats(counts)
    inside = 0
    smallest = 0
    found = false
    total = 0
    for v in counts
        total += Int(v)
        if v == 0
            inside += 1
        elseif !found || Int(v) < smallest
            smallest = Int(v)
            found = true
        end
    end
    return inside, smallest, total
end

function write_results(path, inside, smallest, total)
    open(path, "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
    end
end

function main()
    # 1024 bits is far more than the roughly 210 bits needed to
    # follow one 199-step return near the critical point (the
    # return collapses accumulated error, so precision does not
    # have to grow with the 5000 steps).  It still runs in
    # well under 120 seconds with four threads.
    setprecision(BigFloat, 1024)
    cx0, cy0 = parse_centre("centre.txt")
    s = BigFloat("3e-52")
    xs = [cx0 + (j - 120) * s for j in 0:239]
    ys = [cy0 + (80 - i) * s for i in 0:159]
    counts = compute_counts(xs, ys)
    write_counts("counts.bin", counts)
    inside, smallest, total = compute_stats(counts)
    write_results("results.json", inside, smallest, total)
end

main()
