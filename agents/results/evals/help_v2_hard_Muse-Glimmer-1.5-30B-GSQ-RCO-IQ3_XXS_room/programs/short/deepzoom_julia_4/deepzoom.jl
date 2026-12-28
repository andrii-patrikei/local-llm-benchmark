# Deep zoom into the Mandelbrot set using BigFloat arithmetic.
# Grid: 240 columns (j = 0..239), 160 rows (i = 0..159).
# Point: x + (j - 120) * s,  y + (80 - i) * s, with s = 3e-52.
# z starts at 0, z = z*z + c; count is the first step k (1..5000)
# with |z| > 2, or 0 if there is none.

const N_COLS = 240
const N_ROWS = 160
const MAX_STEPS = 5000
const TWO = 2

function parse_centre()
    xs = nothing
    ys = nothing
    for line in eachline("centre.txt")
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

# Escape count for one c = cr + i*ci, computed with the current
# BigFloat precision.  Uses real and imaginary parts separately.
function count_one(cr, ci)
    zr = BigFloat(0)
    zi = BigFloat(0)
    for k in 1:MAX_STEPS
        a = zr * zr
        b = zi * zi
        nr = a - b + cr
        ni = 2 * zr * zi + ci
        zr = nr
        zi = ni
        if zr * zr + zi * zi > BigFloat(4)
            return k
        end
    end
    return 0
end

# Compute the whole grid at the given BigFloat precision.
# counts[j, i] with j, i 1-based: column j-1, row i-1.
# Julia stores arrays column-by-column, so the file is written
# separately in row-major order (see write_outputs).
function compute_counts(prec, xs, ys)
    setprecision(BigFloat, prec)
    cx = parse(BigFloat, xs)
    cy = parse(BigFloat, ys)
    s = BigFloat(3) * BigFloat(10)^(-52)

    counts = zeros(Int, N_COLS, N_ROWS)

    function worker(jrange)
        setprecision(BigFloat, prec)
        for j in jrange
            # column j-1: offset (j-1-120) = j-121
            cr = cx + (j - 121) * s
            for i in 1:N_ROWS
                # row i-1: offset (80-(i-1)) = 81-i
                ci = cy + (81 - i) * s
                counts[j, i] = count_one(cr, ci)
            end
        end
    end

    # Split columns into chunks, one task per chunk.
    nthreads = max(1, Threads.nthreads())
    chunk = ceil(Int, N_COLS / nthreads)
    ranges = [r for r in Iterators.partition(1:N_COLS, chunk)]
    tasks = [Threads.@spawn worker(r) for r in ranges]
    for t in tasks
        wait(t)
    end
    return counts
end

# Resolve a single point by increasing precision until two
# consecutive precisions agree.
function count_resolved(j, i, xs, ys, first_value)
    # j, i are 1-based array indices.
    setprecision(BigFloat, 512)
    cx = parse(BigFloat, xs)
    cy = parse(BigFloat, ys)
    s = BigFloat(3) * BigFloat(10)^(-52)
    cr = cx + (j - 121) * s
    ci = cy + (81 - i) * s
    prev = first_value
    for prec in (512, 768, 1024, 1536, 2048, 3072)
        setprecision(BigFloat, prec)
        v = count_one(cr, ci)
        if v == prev
            return v
        end
        prev = v
    end
    return prev
end

function write_outputs(counts)
    # counts.bin: unsigned 16-bit little-endian, row after row
    # from row 0, every row from column 0, nothing else.
    open("counts.bin", "w") do io
        for i in 1:N_ROWS
            for j in 1:N_COLS
                v = UInt16(counts[j, i])
                write(io, UInt8(v & 0xFF))
                write(io, UInt8((v >> 8) & 0xFF))
            end
        end
    end

    inside = count(x -> x == 0, counts)
    positive = filter(x -> x > 0, counts)
    smallest = isempty(positive) ? 0 : minimum(positive)
    total = sum(counts)

    open("results.json", "w") do io
        write(io, "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}")
    end
end

function main()
    xs, ys = parse_centre()
    counts_low = compute_counts(256, xs, ys)
    counts_high = compute_counts(384, xs, ys)

    counts = counts_low
    diffs = findall(counts_low .!= counts_high)
    if !isempty(diffs)
        for idx in diffs
            counts[idx] = count_resolved(idx[1], idx[2], xs, ys, counts_low[idx])
        end
    end

    write_outputs(counts)
end

main()
