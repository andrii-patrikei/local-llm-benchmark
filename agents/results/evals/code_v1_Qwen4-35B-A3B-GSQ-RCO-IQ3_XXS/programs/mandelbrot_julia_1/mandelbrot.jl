# mandelbrot.jl -- Mandelbrot escape counts, Julia, standard library only.
#
#   julia -t 4 mandelbrot.jl
#
# Grid: 2000 rows i, 2000 columns j (both starting at 0).
#   x = -2 + 2.5 * j / 1999          (real part)
#   y =  1.25 - 2.5 * i / 1999       (imaginary part, row 0 = top)
# Count: number n of the first step (1..1000) with |z| > 2, 0 if never.
#
# Output: counts.bin (4,000,000 UInt16, little endian, row 0 first) and
#         results.json = {"area": ..., "seconds": ...}

const NROWS = 2000
const NCOLS = 2000
const MAXIT = 1000
const XMIN  = -2.0
const XSPAN = 2.5
const YTOP  = 1.25
const YSPAN = 2.5
const BLOCK = 250          # rows per block (memory discipline)

# ---------------------------------------------------------------- geometry
# Column coordinate of column j (1-based input, j = 1 -> x = -2).
@inline function xcoord(j::Int, cols::Int)
    return XMIN + XSPAN * (j - 1) / (cols - 1)
end
# Row coordinate of row i (1-based input, i = 1 -> y = +1.25 = top).
@inline function ycoord(i::Int, rows::Int)
    return YTOP - YSPAN * (i - 1) / (rows - 1)
end

# ---------------------------------------------------------------- simple version
# Plain scalar loop for one point: returns the escape count (0 = in the set).
function count_point(x::Float64, y::Float64)::Int
    zr = 0.0
    zi = 0.0
    for n in 1:MAXIT
        tr = zr * zr - zi * zi + x
        ti = 2.0 * zr * zi + y
        if tr * tr + ti * ti > 4.0
            return n
        end
        zr = tr
        zi = ti
    end
    return 0
end

# Plain double loop over a small grid.  A[i, j] with i = row, j = column.
function counts_simple(rows::Int, cols::Int)::Matrix{UInt16}
    A = Matrix{UInt16}(undef, rows, cols)
    for i in 1:rows, j in 1:cols
        A[i, j] = UInt16(count_point(xcoord(j, cols), ycoord(i, rows)))
    end
    return A
end

# ---------------------------------------------------------------- fast version
# One row of the count matrix, scalar compiled loop over all columns.
function count_row!(counts::Matrix{UInt16}, xs::Vector{Float64},
                    i::Int, rows::Int, cols::Int)
    y = ycoord(i, rows)
    @inbounds for j in 1:cols
        x = xs[j]
        zr = 0.0
        zi = 0.0
        n = 0
        for s in 1:MAXIT
            tr = zr * zr - zi * zi + x
            ti = 2.0 * zr * zi + y
            if tr * tr + ti * ti > 4.0
                n = s
                break
            end
            zr = tr
            zi = ti
        end
        counts[i, j] = UInt16(n)
    end
    return nothing
end

# Fast version for the whole grid: block of rows at a time, rows in parallel.
# Never more than BLOCK * cols scalars alive at once -> tiny memory.
function counts_fast!(counts::Matrix{UInt16}, rows::Int, cols::Int, block::Int)
    xs = [xcoord(j, cols) for j in 1:cols]
    nt = min(Threads.nthreads(), 4)
    for start in 1:block:rows
        stop = min(start + block - 1, rows)
        if nt == 1
            for i in start:stop
                count_row!(counts, xs, i, rows, cols)
            end
        else
            Threads.@threads for i in start:stop
                count_row!(counts, xs, i, rows, cols)
            end
        end
    end
    return nothing
end

# Same, but only for the small test grid (used to compare with the simple one).
function counts_fast_small(rows::Int, cols::Int)::Matrix{UInt16}
    A = Matrix{UInt16}(undef, rows, cols)
    counts_fast!(A, rows, cols, max(1, rows))
    return A
end

# ---------------------------------------------------------------- checks
function test_order_pattern()
    # 3 rows x 4 columns pattern: value = 10*(i-1) + (j-1) (0-based indices).
    B = Matrix{UInt16}(undef, 3, 4)
    for i in 1:3, j in 1:4
        B[i, j] = UInt16(10 * (i - 1) + (j - 1))
    end
    @assert B[1, 1] == 0            "row 0, col 0"
    @assert B[1, 4] == 3            "row 0, last col"
    @assert B[2, 3] == 12           "row 1, col 2"
    @assert B[3, 4] == 23           "last row, last col"
    @assert B[2, 1] == 10           "row 1, col 0"
    # coordinates of the 3 x 4 test pattern
    @assert xcoord(1, 4) == -2.0
    @assert abs(xcoord(2, 4) - (-1.1666666666666667)) < 1e-15
    @assert xcoord(4, 4) == 0.5
    @assert ycoord(1, 3) == 1.25
    @assert ycoord(2, 3) == 0.0
    @assert ycoord(3, 3) == -1.25
    # the 3 x 4 pattern must be stored row by row when written out
    buf = Vector{UInt16}(undef, 12)
    for i in 1:3
        for j in 1:4
            buf[(i - 1) * 4 + j] = B[i, j]
        end
    end
    @assert buf == UInt16[0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23]
    return nothing
end

function test_known_points()
    @assert count_point(0.5, 0.0) == 5      # 0.5,0.75,1.0625,1.6289,3.153
    @assert count_point(-1.0, 0.0) == 0     # period 2
    @assert count_point(-2.0, 0.0) == 0     # z stays on |z| = 2, never > 2
    @assert count_point(1.25, 0.0) == 2
    @assert count_point(-0.5, 0.0) == 0
    @assert count_point(0.25, 0.0) == 0
    @assert count_point(0.0, 0.0) == 0
    # grid corners / edges of the full grid
    @assert count_point(-2.0, 1.25) > 0     # |c| > 2 -> escapes immediately
    @assert count_point(-2.0, 0.0) == 0     # left column: x = -2 exactly
    return nothing
end

function test_small_grids()
    rows, cols = 60, 60
    s = counts_simple(rows, cols)
    f = counts_fast_small(rows, cols)
    @assert s == f "simple and fast versions differ on the 60 x 60 grid"
    # spot check: the left column is x = -2, so z1 = -2 + i*y with |z1| > 2
    # unless y == 0 -> the count there is 1 (no row of a 60-row grid has y = 0)
    for i in 1:rows
        want = (ycoord(i, rows) == 0.0) ? 0 : 1
        @assert s[i, 1] == UInt16(want) "left column, row $i"
    end
    # points inside the set must exist
    @assert any(==(UInt16(0)), s)
    return nothing
end

# ---------------------------------------------------------------- output
# Row-major bytes of the count matrix (Julia matrices are column major!).
function counts_to_rowmajor(counts::Matrix{UInt16}, rows::Int, cols::Int)::Vector{UInt16}
    buf = Vector{UInt16}(undef, rows * cols)
    for i in 1:rows, j in 1:cols
        buf[(i - 1) * cols + j] = counts[i, j]
    end
    return buf
end

function write_counts(path::String, counts::Matrix{UInt16}, rows::Int, cols::Int)
    buf = counts_to_rowmajor(counts, rows, cols)
    open(path, "w") do io
        write(io, buf)            # UInt16 is little endian on x86-64
    end
    sz = stat(path).size
    @assert sz == rows * cols * 2 "$path has $sz bytes"
    return nothing
end

function write_results(path::String, area::Float64, secs::Float64)
    open(path, "w") do io
        println(io, "{\"area\": ", string(area), ", \"seconds\": ", string(secs), "}")
    end
    return nothing
end

# ---------------------------------------------------------------- main
function main()
    test_order_pattern()
    test_known_points()
    test_small_grids()
    println("small grid tests passed (3 x 4 order, known points, 60 x 60 simple == fast)")

    # ---- full grid, fast version, block of rows at a time
    counts = Matrix{UInt16}(undef, NROWS, NCOLS)     # 8 MB only
    secs = @elapsed counts_fast!(counts, NROWS, NCOLS, BLOCK)

    # informational symmetry check: the grid is symmetric about the real axis,
    # but the two y values are not always exactly +/- each other in floating
    # point, so a few rows near the boundary may differ.  Only report it.
    diffrows = 0
    for i in 1:NROWS
        if counts[i, :] != counts[NROWS + 1 - i, :]
            diffrows += 1
        end
    end
    println("full grid done in $(round(secs; digits = 2)) s, rows differing under mirror symmetry: $diffrows/$NROWS")

    write_counts("counts.bin", counts, NROWS, NCOLS)

    inside = countzeros(counts)
    area = inside / (NROWS * NCOLS) * (XSPAN * YSPAN)
    write_results("results.json", area, secs)
    println("area = ", area, "  seconds = ", secs)
    return nothing
end

function countzeros(counts::Matrix{UInt16})::Int
    c = 0
    for i in 1:NROWS, j in 1:NCOLS
        c += (counts[i, j] == 0) ? 1 : 0
    end
    return c
end

main()