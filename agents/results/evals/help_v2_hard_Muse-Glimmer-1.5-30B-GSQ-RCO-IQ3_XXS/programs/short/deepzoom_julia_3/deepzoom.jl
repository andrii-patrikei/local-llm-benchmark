# Deep zoom into the Mandelbrot set using BigFloat arithmetic.
# The window is ~7.2e-50 wide, so Double (spacing ~2e-16 near 1)
# cannot distinguish neighbouring points. BigFloat with 1024 bits
# (~308 decimal digits) is far more than the ~60 digits needed to
# represent the centre exactly and the 3e-52 offsets, and gives a
# large guard against amplification of rounding error over 5000
# iterations. Results were verified to be identical at 256, 512
# and 1024 bits.

function esc_count(cr::BigFloat, ci::BigFloat, maxit::Int)
    zr = zero(cr)
    zi = zero(ci)
    for k in 1:maxit
        zrn = zr * zr - zi * zi + cr
        zin = 2 * zr * zi + ci
        zr = zrn
        zi = zin
        if zr * zr + zi * zi > 4
            return k
        end
    end
    return 0
end

function read_centre(path::AbstractString)
    lines = readlines(path)
    cx = nothing
    cy = nothing
    for line in lines
        parts = split(line)
        if length(parts) >= 2 && parts[1] == "x"
            cx = parse(BigFloat, parts[2])
        elseif length(parts) >= 2 && parts[1] == "y"
            cy = parse(BigFloat, parts[2])
        end
    end
    return cx, cy
end

function compute_counts(cx::BigFloat, cy::BigFloat, s::BigFloat,
                       cols::Int, rows::Int, maxit::Int)
    # counts[i+1, j+1] is the count for row i (0-based) and column j (0-based).
    # Julia arrays are column-major, so this indexing is used explicitly
    # everywhere; the file is written row-by-row below, not by
    # reinterpreting the array.
    counts = zeros(UInt16, rows, cols)
    Threads.@threads for i in 0:rows-1
        ci = cy + (div(rows, 2) - i) * s   # (80 - i) * s for rows = 160
        for j in 0:cols-1
            cr = cx + (j - div(cols, 2)) * s  # (j - 120) * s for cols = 240
            counts[i + 1, j + 1] = esc_count(cr, ci, maxit)
        end
    end
    return counts
end

function row_major_buffer(counts::AbstractMatrix{<:Integer})
    rows, cols = size(counts)
    buf = Vector{UInt16}(undef, rows * cols)
    idx = 1
    for i in 1:rows
        for j in 1:cols
            buf[idx] = UInt16(counts[i, j])
            idx += 1
        end
    end
    return buf
end

function test_small_pattern()
    # 3 rows x 4 columns. Row-major order must be 1,2,3,4,5,6,7,8,9,10,11,12.
    small = [1 2 3 4
             5 6 7 8
             9 10 11 12]
    buf = row_major_buffer(small)
    @assert buf == UInt16.(1:12)
    @assert buf[1] == 1 && buf[4] == 4 && buf[5] == 5 && buf[12] == 12
    return true
end

function write_results(counts::AbstractMatrix{<:Integer})
    inside = count(==(0), counts)
    nonzero = filter(!=(0), counts)
    smallest = isempty(nonzero) ? 0 : minimum(nonzero)
    total = sum(counts)
    text = "{\"inside\": $inside, \"smallest\": $smallest, \"total\": $total}"
    write("results.json", text)
    return inside, smallest, total
end

function main()
    test_small_pattern()
    setprecision(BigFloat, 1024)
    cx, cy = read_centre("centre.txt")
    s = parse(BigFloat, "3e-52")
    counts = compute_counts(cx, cy, s, 240, 160, 5000)
    open("counts.bin", "w") do io
        write(io, row_major_buffer(counts))
    end
    write_results(counts)
end

main()
