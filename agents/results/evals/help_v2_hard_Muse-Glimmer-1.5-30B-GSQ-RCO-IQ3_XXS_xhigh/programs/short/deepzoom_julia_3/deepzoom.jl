"""
Deep zoom into the Mandelbrot set.

The window is about 7.2e-50 wide, so ordinary floating-point numbers
cannot distinguish neighbouring points.  All arithmetic below is done
with BigFloat at 1024 bits (about 308 decimal digits), far more than
the roughly 52 decimal digits needed to separate the grid points and
far more than the amplification of rounding errors over 5000
iterations.  The result was checked during development to be
elementwise identical at 256, 384, 512 and 1024 bits.
"""

const NROWS = 160
const NCOLS = 240
const MAXITER = 5000
const PRECISION = 1024

"""
Escape count for c = xc + i*yc.

z starts at 0 and each step is z = z^2 + c.  The return value is
the first step number after which |z| > 2, or 0 if that does not
happen within MAXITER steps.

The squares of the current z and the product of its real and
imaginary parts are carried from one step to the next, so each
step needs only three multiplications.
"""
function escape_count(xc::BigFloat, yc::BigFloat)::UInt16
    zr2 = BigFloat(0)   # (real part of current z)^2
    zi2 = BigFloat(0)   # (imaginary part of current z)^2
    prod = BigFloat(0)  # real part * imaginary part of current z
    for n in 1:MAXITER
        nr = zr2 - zi2 + xc
        ni = 2 * prod + yc
        nr2 = nr * nr
        ni2 = ni * ni
        if nr2 + ni2 > 4
            return UInt16(n)
        end
        zr2 = nr2
        zi2 = ni2
        prod = nr * ni
    end
    return UInt16(0)
end

"""
Read the exact centre from centre.txt at the given precision.
The file has two lines: "x ..." and "y ...".
"""
function parse_centre(prec::Int)
    setprecision(BigFloat, prec)
    lines = readlines("centre.txt")
    x = parse(BigFloat, split(lines[1], " ")[2])
    y = parse(BigFloat, split(lines[2], " ")[2])
    return x, y
end

"""
Build the real parts xs[1..NCOLS] and imaginary parts ys[1..NROWS].

Column j (0-based) has real part x + (j - 120) * s and row i
(0-based) has imaginary part y + (80 - i) * s, with s = 3e-52.
xs[j+1] and ys[i+1] hold these values, so the array index is
one more than the 0-based grid coordinate.
"""
function build_axes(x::BigFloat, y::BigFloat, prec::Int)
    setprecision(BigFloat, prec)
    s = BigFloat("3e-52")
    xs = Vector{BigFloat}(undef, NCOLS)
    for j in 0:(NCOLS - 1)
        xs[j + 1] = x + (j - 120) * s
    end
    ys = Vector{BigFloat}(undef, NROWS)
    for i in 0:(NROWS - 1)
        ys[i + 1] = y + (80 - i) * s
    end
    return xs, ys
end

"""
Compute all counts.  counts[i+1, j+1] is the count for row i
and column j (both 0-based).  Rows are processed in parallel;
each thread sets the BigFloat precision itself, so the work is
safe whether or not the precision is thread-local.
"""
function compute_counts(xs::Vector{BigFloat}, ys::Vector{BigFloat}, prec::Int)
    counts = Array{UInt16}(undef, NROWS, NCOLS)
    Threads.@threads for i in 1:NROWS
        setprecision(BigFloat, prec)
        for j in 1:NCOLS
            counts[i, j] = escape_count(xs[j], ys[i])
        end
    end
    return counts
end

"""
Write counts.bin: unsigned 16-bit little-endian integers, row
after row starting at row 0, and within each row column 0 first.
The explicit low-byte-then-high-byte writing guarantees the byte
order, and the loops use (row, column) indices directly, so the
column-major storage order of Julia arrays cannot change the
file order.
"""
function write_counts(counts::AbstractMatrix{UInt16})
    rows = size(counts, 1)
    cols = size(counts, 2)
    open("counts.bin", "w") do io
        for i in 1:rows
            for j in 1:cols
                c = counts[i, j]
                write(io, UInt8(c & 0xFF))
                write(io, UInt8((c >> 8) & 0xFF))
            end
        end
    end
end

"""
Summarise counts into (inside, smallest, total):
inside is the number of zero counts, smallest is the smallest
non-zero count (0 if there is none), and total is the sum of
all counts.
"""
function summarise(counts::AbstractMatrix{UInt16})
    inside = 0
    smallest = 0
    total = Int64(0)
    for i in 1:size(counts, 1)
        for j in 1:size(counts, 2)
            c = counts[i, j]
            total += Int64(c)
            if c == 0
                inside += 1
            elseif smallest == 0 || c < smallest
                smallest = c
            end
        end
    end
    return inside, smallest, total
end

function write_results(counts::AbstractMatrix{UInt16})
    inside, smallest, total = summarise(counts)
    open("results.json", "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
    end
end

function main()
    x, y = parse_centre(PRECISION)
    xs, ys = build_axes(x, y, PRECISION)
    counts = compute_counts(xs, ys, PRECISION)
    write_counts(counts)
    write_results(counts)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
