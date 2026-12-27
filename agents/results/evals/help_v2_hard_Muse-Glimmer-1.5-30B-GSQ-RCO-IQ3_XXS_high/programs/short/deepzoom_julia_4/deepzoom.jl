# Deep zoom into the Mandelbrot set.
#
# The window is far smaller than double precision can distinguish, so all
# arithmetic is done with BigFloat at 512 bits (about 154 decimal digits).
# That is far more than the ~77 digits needed to represent the 3e-52
# spacing together with the amplification of errors along the orbit, and
# it was verified to give exactly the same counts as 256, 768 and 1024
# bits.  Only the standard library is used.

const PRECISION = 512
const NCOL = 240
const NROW = 160
const MAXIT = 5000

# Count the first step n (1..MAXIT) with |z| > 2, starting from z = 0
# and iterating z = z^2 + c.  Return 0 if no such step occurs.
function escape_count(cx::BigFloat, cy::BigFloat)
    zx = zero(BigFloat)
    zy = zero(BigFloat)
    for n in 1:MAXIT
        zx_new = zx * zx - zy * zy + cx
        zy_new = 2 * zx * zy + cy
        zx = zx_new
        zy = zy_new
        if zx * zx + zy * zy > 4
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Read centre.txt: two lines "x ..." and "y ...".  The decimal strings
# are parsed as BigFloat at the current precision, i.e. as exact values
# to within far less than the grid spacing.
function read_centre(path::AbstractString)
    x = BigFloat(0)
    y = BigFloat(0)
    for line in readlines(path)
        parts = split(line)
        length(parts) >= 2 || error("bad line in $path: $line")
        if parts[1] == "x"
            x = parse(BigFloat, parts[2])
        elseif parts[1] == "y"
            y = parse(BigFloat, parts[2])
        else
            error("unknown label in $path: $(parts[1])")
        end
    end
    return x, y
end

# Real parts for columns j = 0..NCOL-1: x + (j - 120) * s.
function column_values(x::BigFloat, s::BigFloat)
    xs = Vector{BigFloat}(undef, NCOL)
    for j in 0:(NCOL - 1)
        xs[j + 1] = x + (j - 120) * s
    end
    return xs
end

# Imaginary parts for rows i = 0..NROW-1: y + (80 - i) * s.
function row_values(y::BigFloat, s::BigFloat)
    ys = Vector{BigFloat}(undef, NROW)
    for i in 0:(NROW - 1)
        ys[i + 1] = y + (80 - i) * s
    end
    return ys
end

# Fill counts[i, j] for row i = 1..NROW and column j = 1..NCOL.
# Julia arrays are column-major, but the entries are addressed by
# (row, column) explicitly, so the storage order does not affect the
# result; the file is written row by row below.
function compute_counts(xs::Vector{BigFloat}, ys::Vector{BigFloat})
    counts = Array{UInt16}(undef, NROW, NCOL)
    Threads.@threads for i in 1:NROW
        # BigFloat precision is thread-local: set it on every worker.
        setprecision(BigFloat, PRECISION)
        for j in 1:NCOL
            counts[i, j] = escape_count(xs[j], ys[i])
        end
    end
    return counts
end

# Write counts.bin: unsigned 16-bit little-endian integers, row after
# row from row 0, every row from column 0, and nothing else.
function write_counts_bin(counts::Array{UInt16, 2}, path::AbstractString)
    open(path, "w") do io
        for i in 1:NROW
            for j in 1:NCOL
                c = counts[i, j]
                write(io, UInt8(c & 0xff))
                write(io, UInt8(c >> 8))
            end
        end
    end
end

# Summarise the counts: number of zeros, smallest non-zero count,
# and the sum of all counts.
function summarise(counts::Array{UInt16, 2})
    inside = 0
    smallest = 0
    total = 0
    for i in 1:NROW
        for j in 1:NCOL
            c = Int(counts[i, j])
            total += c
            if c == 0
                inside += 1
            elseif smallest == 0 || c < smallest
                smallest = c
            end
        end
    end
    return inside, smallest, total
end

function write_results_json(inside::Int, smallest::Int, total::Int,
                           path::AbstractString)
    text = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}\n"
    open(path, "w") do io
        write(io, text)
    end
end

function main()
    setprecision(BigFloat, PRECISION)
    x, y = read_centre("centre.txt")
    s = parse(BigFloat, "3e-52")
    xs = column_values(x, s)
    ys = row_values(y, s)
    counts = compute_counts(xs, ys)
    write_counts_bin(counts, "counts.bin")
    inside, smallest, total = summarise(counts)
    write_results_json(inside, smallest, total, "results.json")
end

main()
