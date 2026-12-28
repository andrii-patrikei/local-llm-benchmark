const NROWS = 160
const NCOLS = 240
const MAXSTEPS = 5000
const PRECISION = 512

function parse_centre(path::String)
    setprecision(BigFloat, PRECISION)
    cx0 = BigFloat(0)
    cy0 = BigFloat(0)
    text = read(path, String)
    for line in split(text, '\n'; keepempty=false)
        stripped = strip(line)
        if isempty(stripped)
            continue
        end
        parts = split(stripped)
        if length(parts) < 2
            error("bad centre line: " * stripped)
        end
        if parts[1] == "x"
            cx0 = parse(BigFloat, parts[2])
        elseif parts[1] == "y"
            cy0 = parse(BigFloat, parts[2])
        else
            error("unknown centre line: " * stripped)
        end
    end
    return cx0, cy0
end

function build_axes(cx0::BigFloat, cy0::BigFloat)
    setprecision(BigFloat, PRECISION)
    s = parse(BigFloat, "3e-52")
    xs = Vector{BigFloat}(undef, NCOLS)
    for j in 0:(NCOLS - 1)
        xs[j + 1] = cx0 + (j - 120) * s
    end
    ys = Vector{BigFloat}(undef, NROWS)
    for i in 0:(NROWS - 1)
        ys[i + 1] = cy0 + (80 - i) * s
    end
    return xs, ys
end

function escape_count(cx::BigFloat, cy::BigFloat, maxsteps::Int)
    setprecision(BigFloat, PRECISION)
    zr = BigFloat(0)
    zi = BigFloat(0)
    for k in 1:maxsteps
        zr, zi = zr * zr - zi * zi + cx, 2 * zr * zi + cy
        if zr * zr + zi * zi > 4
            return k
        end
    end
    return 0
end

function compute_grid(xs::Vector{BigFloat}, ys::Vector{BigFloat})
    counts = Array{UInt16}(undef, NROWS, NCOLS)
    Base.Threads.@threads for i in 1:NROWS
        for j in 1:NCOLS
            counts[i, j] = UInt16(escape_count(xs[j], ys[i], MAXSTEPS))
        end
    end
    return counts
end

function write_counts_bin(path::String, counts::Array{UInt16, 2})
    open(path, "w") do io
        for i in 1:NROWS
            for j in 1:NCOLS
                v = counts[i, j]
                write(io, UInt8(v % UInt16(256)))
                write(io, UInt8(v >> 8))
            end
        end
    end
end

function compute_stats(counts::Array{UInt16, 2})
    inside = 0
    smallest = 0
    total = Int64(0)
    for i in 1:NROWS
        for j in 1:NCOLS
            v = Int64(counts[i, j])
            total += v
            if v == 0
                inside += 1
            elseif smallest == 0 || v < smallest
                smallest = v
            end
        end
    end
    return inside, smallest, total
end

function write_results_json(path::String, inside::Int, smallest::Int, total::Int64)
    text = "{\"inside\": " * string(inside) * ", \"smallest\": " * string(smallest) * ", \"total\": " * string(total) * "}"
    write(path, text)
end

function main()
    cx0, cy0 = parse_centre("centre.txt")
    xs, ys = build_axes(cx0, cy0)
    counts = compute_grid(xs, ys)
    write_counts_bin("counts.bin", counts)
    inside, smallest, total = compute_stats(counts)
    write_results_json("results.json", inside, smallest, total)
end

main()
