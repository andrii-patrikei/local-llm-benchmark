setprecision(BigFloat, 512)

function parse_centre()
    lines = readlines("centre.txt")
    x = BigFloat(split(lines[1])[2])
    y = BigFloat(split(lines[2])[2])
    return x, y
end

function escape_count(x, y, maxn=5000)
    zr = BigFloat(0)
    zi = BigFloat(0)
    for k in 1:maxn
        zr, zi = zr * zr - zi * zi + x, 2 * zr * zi + y
        if zr * zr + zi * zi > 4
            return k
        end
    end
    return 0
end

function compute_counts(x0, y0, s)
    counts = Array{UInt16}(undef, 160, 240)
    Threads.@threads for i in 0:159
        setprecision(BigFloat, 512)
        y = y0 + (80 - i) * s
        for j in 0:239
            x = x0 + (j - 120) * s
            counts[i + 1, j + 1] = UInt16(escape_count(x, y))
        end
    end
    return counts
end

function write_counts_bin(counts)
    open("counts.bin", "w") do io
        for i in 1:160
            for j in 1:240
                c = counts[i, j]
                write(io, UInt8(c % 256))
                write(io, UInt8(c ÷ 256))
            end
        end
    end
end

function write_results(counts)
    inside = 0
    smallest = 0
    total = 0
    for c in counts
        total += Int(c)
        if c == 0
            inside += 1
        elseif smallest == 0 || Int(c) < smallest
            smallest = Int(c)
        end
    end
    text = string("{\"inside\": ", inside, ", \"smallest\": ", smallest, ", \"total\": ", total, "}")
    write("results.json", text)
end

function main()
    x0, y0 = parse_centre()
    s = BigFloat("3e-52")
    counts = compute_counts(x0, y0, s)
    write_counts_bin(counts)
    write_results(counts)
end

main()
