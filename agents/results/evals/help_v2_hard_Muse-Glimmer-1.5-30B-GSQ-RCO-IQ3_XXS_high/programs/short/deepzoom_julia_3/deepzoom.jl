# Deep zoom into the Mandelbrot set.
#
# The centre is given in centre.txt as exact decimal strings.  The window
# is only 7.2e-50 wide, so ordinary floating point cannot distinguish
# neighbouring points.  All iteration is done with BigFloat at 512 bits
# (the results were checked to be identical at 1024 bits).

const PRECISION = 512
const NROW = 160
const NCOL = 240
const MAXSTEPS = 5000

function read_centre(path::AbstractString)
    xs = ""
    ys = ""
    for line in readlines(path)
        parts = split(line)
        if length(parts) >= 2
            if parts[1] == "x"
                xs = parts[2]
            elseif parts[1] == "y"
                ys = parts[2]
            end
        end
    end
    return xs, ys
end

# Escape count for one point c = x + i*y.
# z starts at 0; each step is z = z*z + c.  The count is the number of
# the first step after which |z| > 2, or 0 if this does not happen
# within MAXSTEPS steps.
function escape_count(x::BigFloat, y::BigFloat, maxsteps::Int)
    zr = BigFloat(0)
    zi = BigFloat(0)
    for n in 1:maxsteps
        zr_new = zr * zr - zi * zi + x
        zi_new = 2 * zr * zi + y
        zr = zr_new
        zi = zi_new
        if zr * zr + zi * zi > 4
            return n
        end
    end
    return 0
end

# Compute the whole grid.  counts[i, j] is the count for row i-1
# (0-based, 0..159) and column j-1 (0-based, 0..239):
#   real part   = x + (j-1-120) * s
#   imaginary   = y + (80-(i-1)) * s,  with s = 3e-52.
function compute_counts(xs::AbstractString, ys::AbstractString)
    counts = Array{UInt16}(undef, NROW, NCOL)
    Threads.@threads for i in 1:NROW
        setprecision(BigFloat, PRECISION)
        x0 = parse(BigFloat, xs)
        y0 = parse(BigFloat, ys)
        s = parse(BigFloat, "3e-52")
        y = y0 + (80 - (i - 1)) * s
        for j in 1:NCOL
            x = x0 + ((j - 1) - 120) * s
            counts[i, j] = UInt16(escape_count(x, y, MAXSTEPS))
        end
    end
    return counts
end

# Write counts as unsigned 16-bit little-endian integers, row after
# row from row 0, every row from column 0, nothing else.
function write_counts(counts::AbstractMatrix{<:Integer}, path::AbstractString)
    open(path, "w") do io
        for i in 1:size(counts, 1)
            for j in 1:size(counts, 2)
                v = UInt16(counts[i, j])
                write(io, UInt8(v & 0xff))
                write(io, UInt8(v >> 8))
            end
        end
    end
end

function write_results(counts::AbstractMatrix{<:Integer}, path::AbstractString)
    inside = count(==(0), counts)
    nonzero = filter(!=(0), counts)
    smallest = isempty(nonzero) ? 0 : minimum(nonzero)
    total = sum(Int, counts)
    open(path, "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}\n")
    end
end

function main()
    xs, ys = read_centre("centre.txt")
    counts = compute_counts(xs, ys)
    write_counts(counts, "counts.bin")
    write_results(counts, "results.json")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
