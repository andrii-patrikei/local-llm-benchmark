function escape_count(cx, cy)
    setprecision(BigFloat, 384)
    zr = zero(BigFloat)
    zi = zero(BigFloat)
    for n in 1:5000
        zr, zi = zr * zr - zi * zi + cx, 2 * zr * zi + cy
        if zr * zr + zi * zi > 4
            return n
        end
    end
    return 0
end

function compute_row!(counts, i, x0, y0, s)
    for j in 0:239
        cx = x0 + (j - 120) * s
        cy = y0 + (80 - i) * s
        counts[i + 1, j + 1] = UInt16(escape_count(cx, cy))
    end
    return counts
end

function main()
    setprecision(BigFloat, 384)
    xs = ""
    ys = ""
    for line in readlines("centre.txt")
        parts = split(line)
        if length(parts) >= 2 && parts[1] == "x"
            xs = parts[2]
        elseif length(parts) >= 2 && parts[1] == "y"
            ys = parts[2]
        end
    end
    x0 = BigFloat(xs)
    y0 = BigFloat(ys)
    s = BigFloat("3e-52")

    counts = zeros(UInt16, 160, 240)  # counts[i+1, j+1], i row, j column

    Threads.@threads for i in 0:159
        compute_row!(counts, i, x0, y0, s)
    end

    # counts.bin: row after row from row 0, every row from column 0,
    # unsigned 16-bit little-endian, nothing else.
    open("counts.bin", "w") do io
        for i in 1:160
            for j in 1:240
                v = counts[i, j]
                write(io, UInt8(v % UInt16(256)))
                write(io, UInt8(v ÷ UInt16(256)))
            end
        end
    end

    inside = 0
    smallest = 0
    total = 0
    for v in counts
        total += Int(v)
        if v == 0
            inside += 1
        elseif smallest == 0 || Int(v) < smallest
            smallest = Int(v)
        end
    end
    # smallest must be the smallest non-zero count; if all zero it stays 0,
    # but the window is not all inside in practice. Handle explicitly:
    if inside == 160 * 240
        smallest = 0
    end
    json = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}"
    write("results.json", json)
    println(json)
end

main()
