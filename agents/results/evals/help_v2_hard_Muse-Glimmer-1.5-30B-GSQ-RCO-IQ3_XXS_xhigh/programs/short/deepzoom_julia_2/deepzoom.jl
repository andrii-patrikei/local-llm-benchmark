# Deep zoom into the Mandelbrot set.
#
# The centre is given with 60 decimal places and the window is only
# 7.2e-50 wide, so ordinary floating-point numbers cannot distinguish
# the grid points.  All arithmetic is done with BigFloat at 512 bits
# (about 154 decimal digits).  Empirically, 208 bits already agree
# with 1024 bits on every grid point, so 512 bits is a comfortable
# safety margin and still runs in well under 120 seconds with 4 threads.
#
# Grid: 240 columns (j = 0..239) and 160 rows (i = 0..159).
#   c = (x + (j - 120) * s) + (y + (80 - i) * s) * im,  s = 3e-52
# Iteration: z starts at 0, z = z*z + c.  The count is the first step
# (1..5000) after which |z| > 2, or 0 if that never happens.

const NROWS = 160
const NCOLS = 240
const MAXITER = 5000
const PRECISION_BITS = 512

function escape_count(cx::BigFloat, cy::BigFloat)::UInt16
    zx = BigFloat(0)
    zy = BigFloat(0)
    four = BigFloat(4)
    for n in 1:MAXITER
        a = zx * zx
        b = zy * zy
        nx = a - b + cx
        ny = 2 * zx * zy + cy
        if nx * nx + ny * ny > four
            return UInt16(n)
        end
        zx = nx
        zy = ny
    end
    return UInt16(0)
end

function parse_centre(filename::String)
    # The file has two lines, "x ..." and "y ...", taken as exact.
    lines = readlines(filename)
    xs = nothing
    ys = nothing
    for line in lines
        parts = split(line)
        if length(parts) >= 2 && parts[1] == "x"
            xs = parts[2]
        elseif length(parts) >= 2 && parts[1] == "y"
            ys = parts[2]
        end
    end
    if xs === nothing || ys === nothing
        error("centre.txt must contain an x line and a y line")
    end
    return BigFloat(xs), BigFloat(ys)
end

function compute_counts(x0::BigFloat, y0::BigFloat, s::BigFloat)
    # counts[i, j] in Julia (1-based) is the count for row i-1 and
    # column j-1.  Julia arrays are column-major, so the first index
    # is the row and the second index is the column.
    counts = Array{UInt16}(undef, NROWS, NCOLS)
    Threads.@threads for i in 1:NROWS
        for j in 1:NCOLS
            cx = x0 + (j - 121) * s
            cy = y0 + (81 - i) * s
            counts[i, j] = escape_count(cx, cy)
        end
    end
    return counts
end

function write_counts_bin(counts::Array{UInt16,2}, filename::String)
    # Row after row from row 0, column 0 within each row, unsigned
    # 16-bit little-endian, nothing else.  Bytes are written explicitly
    # as low byte then high byte, so the order does not depend on the
    # machine's endianness.
    open(filename, "w") do io
        for i in 1:NROWS
            for j in 1:NCOLS
                v = counts[i, j]
                write(io, UInt8(v & 0xFF))
                write(io, UInt8(v >> 8))
            end
        end
    end
end

function write_results_json(counts::Array{UInt16,2}, filename::String)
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
    open(filename, "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
        write(io, "\n")
    end
end

function main()
    setprecision(BigFloat, PRECISION_BITS)
    x0, y0 = parse_centre("centre.txt")
    s = BigFloat("3e-52")
    counts = compute_counts(x0, y0, s)
    write_counts_bin(counts, "counts.bin")
    write_results_json(counts, "results.json")
end

main()
