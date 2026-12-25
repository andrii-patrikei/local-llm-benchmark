using Base.Threads

# Simple (reference) version: plain loops, scalar iteration.
function simple_count(cx::Float64, cy::Float64, maxiter::Int=1000)
    zx = 0.0
    zy = 0.0
    for n in 1:maxiter
        # z = z^2 + c
        newx = zx * zx - zy * zy + cx
        newy = 2.0 * zx * zy + cy
        zx = newx
        zy = newy
        if zx * zx + zy * zy > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

function simple_grid(nrows::Int, ncols::Int)
    A = Matrix{UInt16}(undef, nrows, ncols)
    for i in 1:nrows
        y = 1.25 - 2.5 * (i - 1) / (ncols - 1)  # same region as full grid: use ncols-1=1999 in full; for small test use 59? See below
        # NOTE: for the 60x60 test the spec says "same region", i.e. endpoints -2..0.5 / 1.25..-1.25
        # so denominator should be ncols-1 and nrows-1 respectively.
        y = 1.25 - 2.5 * (i - 1) / (nrows - 1)
        for j in 1:ncols
            x = -2.0 + 2.5 * (j - 1) / (ncols - 1)
            A[i, j] = simple_count(x, y)
        end
    end
    return A
end

# Fast count: same arithmetic, @inline so it compiles into the loops.
@inline function fast_count(cx::Float64, cy::Float64)
    zx = 0.0
    zy = 0.0
    for n in 1:1000
        newx = zx * zx - zy * zy + cx
        newy = 2.0 * zx * zy + cy
        zx = newx
        zy = newy
        if zx * zx + zy * zy > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Fast block: rows first0 .. first0+block_rows-1 (0-based), all columns.
# Julia arrays are column-major; we index A[r, j] with r=row, j=column,
# and the caller writes rows in order r=1..block_rows, j=1..ncols.
function fast_block(first0::Int, block_rows::Int, ncols::Int)
    block = Matrix{UInt16}(undef, block_rows, ncols)
    Threads.@threads for r in 1:block_rows
        i = first0 + r - 1
        y = 1.25 - 2.5 * i / (ncols - 1)
        # For square grids nrows==ncols, denominator above is correct.
        # (Full grid is 2000x2000, small test is 60x60.)
        for j in 1:ncols
            x = -2.0 + 2.5 * (j - 1) / (ncols - 1)
            block[r, j] = fast_count(x, y)
        end
    end
    return block
end

function fast_grid(nrows::Int, ncols::Int)
    A = Matrix{UInt16}(undef, nrows, ncols)
    first0 = 0
    while first0 < nrows
        br = min(64, nrows - first0)
        block = fast_block(first0, br, ncols)
        for r in 1:br
            for j in 1:ncols
                A[first0 + r, j] = block[r, j]
            end
        end
        first0 += br
    end
    return A
end

# Write a matrix row-by-row, row 0 first, as little-endian UInt16 bytes.
# This is the order counts.bin must have, regardless of Julia's column-major storage.
function write_row(io, row_vals)
    for v in row_vals
        write(io, UInt8(v & 0xFF))
        write(io, UInt8((v >> 8) & 0xFF))
    end
end

function test_order()
    # 3 rows x 4 columns pattern: value = (row)*4 + col (0-based), row-major order.
    A = Matrix{UInt16}(undef, 3, 4)
    for i in 1:3
        for j in 1:4
            A[i, j] = UInt16((i - 1) * 4 + (j - 1))
        end
    end
    io = IOBuffer()
    for i in 1:3
        write_row(io, view(A, i, :))
    end
    data = take!(io)
    # Expected little-endian bytes for 0,1,2,...,11
    expected = UInt8[]
    for v in 0:11
        push!(expected, UInt8(v & 0xFF))
        push!(expected, UInt8((v >> 8) & 0xFF))
    end
    @assert data == expected "row/column order test failed"
    println("order test 3x4: OK (row-major, row 0 first)")
end

function main()
    test_order()

    # Small-grid equivalence test: 60 x 60, same region.
    println("small grid test: 60x60, threads=$(Threads.nthreads())")
    t1 = time()
    S = simple_grid(60, 60)
    t2 = time()
    F = fast_grid(60, 60)
    t3 = time()
    @assert S == F "simple and fast disagree on 60x60"
    println("small grid test: OK, simple $(round(t2-t1, digits=2))s, fast $(round(t3-t2, digits=2))s")

    # Full grid, blocked, using y-symmetry: rows 0..999 computed;
    # row 1999-i has y negated, and iteration counts are identical.
    nrows = 2000
    ncols = 2000
    upper = Matrix{UInt16}(undef, 1000, ncols)  # 4 MB only
    zero_upper = 0
    start = time()
    open("counts.bin", "w") do io
        first0 = 0
        while first0 < 1000
            br = min(64, 1000 - first0)
            block = fast_block(first0, br, ncols)
            for r in 1:br
                for j in 1:ncols
                    v = block[r, j]
                    upper[first0 + r, j] = v
                    if v == 0
                        zero_upper += 1
                    end
                end
                write_row(io, view(block, r, :))
            end
            first0 += br
        end
        # Lower half: rows 1000..1999 mirror rows 999..0.
        for i in 1000:1999
            src = 1999 - i  # 0-based
            write_row(io, view(upper, src + 1, :))
        end
    end
    seconds = time() - start
    total_zero = 2 * zero_upper
    area = (total_zero / 4_000_000.0) * 6.25
    open("results.json", "w") do io
        write(io, "{\"area\": $(area), \"seconds\": $(seconds)}")
    end
    println("full grid done: area=$area seconds=$seconds zero=$total_zero")
end

main()
