# Mandelbrot set, double precision.
# Grid: 2000 rows i, 2000 columns j, both from 0.
#   x = -2 + 2.5 * j / 1999
#   y = 1.25 - 2.5 * i / 1999   (row 0 is top)
# Count: iterate z = z^2 + c from z = 0; count is first n (1..1000)
# with |z| > 2, or 0 if none within 1000 steps.

const MAXITER = 1000
const FULL_ROWS = 2000
const FULL_COLS = 2000
const BLOCK_ROWS = 100

# Count for one point (plain, simple version).
function count_point(x::Float64, y::Float64) :: UInt16
    zx = 0.0
    zy = 0.0
    for n in 1:MAXITER
        # z = z^2 + c
        new_zx = zx * zx - zy * zy + x
        new_zy = 2.0 * zx * zy + y
        zx = new_zx
        zy = new_zy
        if zx * zx + zy * zy > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Simple version with plain loops. Returns Matrix{UInt16} indexed A[i,j]
# with i = row (1-based here), j = column (1-based here).
function compute_simple(rows::Int, cols::Int) :: Matrix{UInt16}
    A = Matrix{UInt16}(undef, rows, cols)
    for i in 1:rows
        y = 1.25 - 2.5 * (i - 1) / (rows - 1) * (rows == FULL_ROWS ? 1.0 : 1.0)
        # For the small test grid the same region is used, so the
        # denominator must be cols-1 / rows-1 as in the specification
        # generalised: x uses /1999 only for the full grid. For a
        # general small grid use (rows-1) and (cols-1) respectively,
        # which for 2000 gives 1999. This keeps the same region.
        y = 1.25 - 2.5 * (i - 1) / (rows - 1)
        for j in 1:cols
            x = -2.0 + 2.5 * (j - 1) / (cols - 1)
            A[i, j] = count_point(x, y)
        end
    end
    return A
end

# Fast version for one block of rows. Returns a flat Vector{UInt16}
# in row-major order: index (i-1)*cols + j for local row i, column j.
# xs is precomputed for all columns (same for every block).
# start_row is the 0-based first row of the block in the full grid.
function compute_block_fast(xs::Vector{Float64}, start_row::Int, block_rows::Int, cols::Int) :: Vector{UInt16}
    out = Vector{UInt16}(undef, block_rows * cols)
    Threads.@threads for li in 1:block_rows
        i0 = start_row + li - 1          # 0-based row in full grid
        y = 1.25 - 2.5 * i0 / (FULL_ROWS - 1)
        @inbounds for j in 1:cols
            x = xs[j]
            zx = 0.0
            zy = 0.0
            cnt = UInt16(0)
            for n in 1:MAXITER
                new_zx = zx * zx - zy * zy + x
                new_zy = 2.0 * zx * zy + y
                zx = new_zx
                zy = new_zy
                if zx * zx + zy * zy > 4.0
                    cnt = UInt16(n)
                    break
                end
            end
            out[(li - 1) * cols + j] = cnt
        end
    end
    return out
end

# Fast version for a whole (small) grid, using the same block routine
# but with the small grid's own denominators. For the 60x60 test the
# region is the same, so x/y use (cols-1) / (rows-1).
function compute_fast_small(rows::Int, cols::Int) :: Vector{UInt16}
    xs = [ -2.0 + 2.5 * (j - 1) / (cols - 1) for j in 1:cols ]
    out = Vector{UInt16}(undef, rows * cols)
    # Single block; reuse the iteration logic with small-grid y scaling.
    Threads.@threads for i in 1:rows
        y = 1.25 - 2.5 * (i - 1) / (rows - 1)
        @inbounds for j in 1:cols
            x = xs[j]
            zx = 0.0
            zy = 0.0
            cnt = UInt16(0)
            for n in 1:MAXITER
                new_zx = zx * zx - zy * zy + x
                new_zy = 2.0 * zx * zy + y
                zx = new_zx
                zy = new_zy
                if zx * zx + zy * zy > 4.0
                    cnt = UInt16(n)
                    break
                end
            end
            out[(i - 1) * cols + j] = cnt
        end
    end
    return out
end

# Test the Julia column-major storage / row-major file order on a 3x4 pattern.
function test_order()
    rows, cols = 3, 4
    A = Matrix{UInt16}(undef, rows, cols)
    for i in 1:rows, j in 1:cols
        A[i, j] = UInt16((i - 1) * cols + (j - 1))  # row-major value
    end
    @assert A[1, 1] == 0 && A[1, 4] == 3 && A[2, 1] == 4 && A[3, 4] == 11
    @assert A[2, 3] == 6  # row 2 (0-based 1), col 3 (0-based 2)
    # Row-major flat buffer: writing it gives row after row.
    flat = Vector{UInt16}(undef, rows * cols)
    for i in 1:rows, j in 1:cols
        flat[(i - 1) * cols + j] = A[i, j]
    end
    @assert flat == UInt16[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    tmp = tempname()
    open(tmp, "w") do io
        write(io, flat)
    end
    data = Vector{UInt16}(undef, length(flat))
    open(tmp, "r") do io
        read!(io, data)
    end
    @assert data == flat
    rm(tmp; force = true)
    println("order test (3x4) passed")
end

function main()
    test_order()

    # Small-grid test: 60x60, simple vs fast.
    small_rows, small_cols = 60, 60
    A_simple = compute_simple(small_rows, small_cols)
    flat_fast = compute_fast_small(small_rows, small_cols)
    for i in 1:small_rows, j in 1:small_cols
        if A_simple[i, j] != flat_fast[(i - 1) * small_cols + j]
            error("simple and fast disagree at ($i,$j): $(A_simple[i,j]) vs $(flat_fast[(i-1)*small_cols+j])")
        end
    end
    println("small grid 60x60: simple and fast agree")

    # Full grid with the fast version, in blocks of rows.
    xs = [ -2.0 + 2.5 * (j - 1) / (FULL_COLS - 1) for j in 1:FULL_COLS ]

    t0 = time()
    total_zero = 0
    open("counts.bin", "w") do io
        for start_row in 0:BLOCK_ROWS:FULL_ROWS - 1
            br = min(BLOCK_ROWS, FULL_ROWS - start_row)
            block = compute_block_fast(xs, start_row, br, FULL_COLS)
            total_zero += count(x -> x == UInt16(0), block)
            write(io, block)  # flat vector: row after row, little endian
        end
    end
    seconds = time() - t0
    area = total_zero / (FULL_ROWS * FULL_COLS) * 6.25
    println("full grid: area=$area seconds=$seconds zero=$total_zero")

    # Write results.json (only the two required keys).
    open("results.json", "w") do io
        write(io, "{\"area\": $area, \"seconds\": $seconds}")
    end
end

main()
