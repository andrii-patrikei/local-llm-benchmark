function escape_count(cx::BigFloat, cy::BigFloat, maxit::Int)::UInt16
    zr = BigFloat(0)
    zi = BigFloat(0)
    for k in 1:maxit
        a = zr * zr
        b = zi * zi
        nr = a - b + cx
        ni = 2 * zr * zi + cy
        zr = nr
        zi = ni
        if nr * nr + ni * ni > BigFloat(4)
            return UInt16(k)
        end
    end
    return UInt16(0)
end

function compute_counts(xs::BigFloat, ys::BigFloat, s::BigFloat)::Array{UInt16,2}
    counts = Array{UInt16}(undef, 160, 240)
    Threads.@threads for i in 0:159
        cy = ys + (80 - i) * s
        for j in 0:239
            cx = xs + (j - 120) * s
            counts[i + 1, j + 1] = escape_count(cx, cy, 5000)
        end
    end
    return counts
end

function write_counts(counts::Array{UInt16,2}, filename::AbstractString)
    open(filename, "w") do io
        for i in 1:160
            for j in 1:240
                write(io, counts[i, j])
            end
        end
    end
end

function write_results(counts::Array{UInt16,2}, filename::AbstractString)
    inside = count(x -> x == 0, counts)
    nonzero = filter(x -> x != 0, counts)
    smallest = isempty(nonzero) ? 0 : minimum(nonzero)
    total = sum(counts)
    open(filename, "w") do io
        print(io, "{\"inside\": ", inside,
              ", \"smallest\": ", smallest,
              ", \"total\": ", total, "}")
    end
end

function main()
    setprecision(BigFloat, 1024)
    lines = readlines("centre.txt")
    xs = parse(BigFloat, split(lines[1], " ")[2])
    ys = parse(BigFloat, split(lines[2], " ")[2])
    s = parse(BigFloat, "3e-52")
    counts = compute_counts(xs, ys, s)
    write_counts(counts, "counts.bin")
    write_results(counts, "results.json")
end

main()
