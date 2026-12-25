import Base.Threads: @threads
import Base.Threads

# ---------------------------------------------------------------------------
# Mandelbrot escape count for one point, plain / simple version.
# z starts at 0; repeat z = z^2 + c. Return the first step n (1..maxit)
# with |z| > 2, or 0 if that never happens within maxit steps.
# ---------------------------------------------------------------------------
function count_simple(x::Float64, y::Float64, maxit::Int)::UInt16
    c = Complex{Float64}(x, y)
    z = Complex{Float64}(0.0, 0.0)
    for n in 1:maxit
        z = z * z + c
        if abs(z) > 2.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Simple full-grid version. The result is stored in a flat, row-major
# vector: element (i, j) (0-based) is at index i * ncols + j + 1.
# Row 0 is the top (y = 1.25).
function compute_simple(nrows::Int, ncols::Int, maxit::Int)::Vector{UInt16}
    out = Vector{UInt16}(undef, nrows * ncols)
    for i in 0:(nrows - 1)
        y = 1.25 - 2.5 * i / (nrows - 1)
        for j in 0:(ncols - 1)
            x = -2.0 + 2.5 * j / (ncols - 1)
            out[i * ncols + j + 1] = count_simple(x, y, maxit)
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# Fast version: compiled loops over rows, parallelised with Threads.@threads.
# Writes into a flat, row-major block buffer for rows
# row_first .. row_first + nrows_block - 1 (0-based global rows).
# Only real/imaginary scalars are used (no Complex allocation in the loop),
# and the escape test uses x^2 + y^2 > 4.
# ---------------------------------------------------------------------------
function compute_fast_block!(out::Vector{UInt16}, row_first::Int,
                            nrows_block::Int, nrows::Int, ncols::Int,
                            maxit::Int, xs::Vector{Float64})::Nothing
    @threads for r in 1:nrows_block
        i = row_first + r - 1          # 0-based global row
        y = 1.25 - 2.5 * i / (nrows - 1)
        base = (r - 1) * ncols        # 0-based offset of this row in out
        @inbounds for j in 1:ncols
            x = xs[j]
            # iterate z = z^2 + c with z = 0 initially
            zr = 0.0
            zi = 0.0
            cnt = UInt16(0)
            for n in 1:maxit
                # z = z^2 + c ; use old zr, zi for both components
                newr = zr * zr - zi * zi + x
                newi = 2.0 * zr * zi + y
                zr = newr
                zi = newi
                if zr * zr + zi * zi > 4.0
                    cnt = UInt16(n)
                    break
                end
            end
            out[base + j] = cnt
        end
    end
    return nothing
end

# Fast version for a whole (square) grid, using blocks of rows so that
# only one block (plus the x-coordinates) is ever in memory.
function compute_fast(nrows::Int, ncols::Int, maxit::Int,
                      block_rows::Int)::Vector{UInt16}
    xs = Vector{Float64}(undef, ncols)
    for j in 0:(ncols - 1)
        xs[j + 1] = -2.0 + 2.5 * j / (ncols - 1)
    end
    out = Vector{UInt16}(undef, nrows * ncols)
    for row_first in 0:block_rows:(nrows - 1)
        nb = min(block_rows, nrows - row_first)
        block = Vector{UInt16}(undef, nb * ncols)
        compute_fast_block!(block, row_first, nb, nrows, ncols, maxit, xs)
        # copy block (row-major) into out
        copyto!(out, row_first * ncols + 1, block, 1, nb * ncols)
    end
    return out
end

function main()
    # --- Test of row/column order on a small 3 x 4 pattern -------------
    # Flat row-major layout: index = i * 4 + j + 1 for (i, j) 0-based.
    pat = Vector{UInt16}(undef, 12)
    for i in 0:2
        for j in 0:3
            pat[i * 4 + j + 1] = UInt16(i * 10 + j)
        end
    end
    for i in 0:2, j in 0:3
        @assert pat[i * 4 + j + 1] == UInt16(i * 10 + j)
    end
    # Also check that a Julia 2-D array A[i, j] is column-major:
    # A[1, 2] is stored after A[1, 1] and A[2, 1] (row index varies first).
    A = reshape(collect(1:12), 3, 4)   # A[i, j] = i + 3*(j-1)
    @assert A[1, 2] == 4 && A[2, 1] == 2
    @assert A[3, 4] == 12

    # --- Small-grid test: simple vs fast (60 x 60, same region) --------
    small = compute_simple(60, 60, 1000)
    xs60 = Vector{Float64}(undef, 60)
    for j in 0:59
        xs60[j + 1] = -2.0 + 2.5 * j / 59
    end
    fast60 = Vector{UInt16}(undef, 60 * 60)
    compute_fast_block!(fast60, 0, 60, 60, 60, 1000, xs60)
    @assert small == fast60
    # also check compute_fast (block driver) on the small grid
    @assert compute_fast(60, 60, 1000, 20) == small
    println("small-grid test passed (60x60, threads=$(Threads.nthreads()))")

    # --- Full grid, in row blocks, writing counts.bin as we go --------
    N = 2000
    maxit = 1000
    block_rows = 50
    xs = Vector{Float64}(undef, N)
    for j in 0:(N - 1)
        xs[j + 1] = -2.0 + 2.5 * j / (N - 1)
    end

    zeros_count = 0
    t0 = time()
    open("counts.bin", "w") do io
        for row_first in 0:block_rows:(N - 1)
            nb = min(block_rows, N - row_first)
            block = Vector{UInt16}(undef, nb * N)
            compute_fast_block!(block, row_first, nb, N, N, maxit, xs)
            zeros_count += count(x -> x == UInt16(0), block)
            # write! uses native (little-endian on x86) byte order,
            # row after row, row 0 first, and nothing else.
            write(io, block)
        end
    end
    seconds = time() - t0
    area = (zeros_count / (N * N)) * 6.25

    open("results.json", "w") do io
        write(io, "{\"area\": $area, \"seconds\": $seconds}\n")
    end
    println("area=$area seconds=$seconds zeros=$zeros_count")
end

main()
