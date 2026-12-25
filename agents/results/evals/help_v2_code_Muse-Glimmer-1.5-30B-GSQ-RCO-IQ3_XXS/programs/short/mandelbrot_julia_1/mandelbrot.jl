using Printf

const MAXITER = 1000

# Coordinates for a grid of size nrows x ncols (0-based i, j as in the task).
function coord_x(j, ncols)
    return -2.0 + 2.5 * j / (ncols - 1)
end
function coord_y(i, nrows)
    return 1.25 - 2.5 * i / (nrows - 1)
end

# Simple version: plain loops, scalar iteration.
function count_simple(x, y)
    zr = 0.0
    zi = 0.0
    for n in 1:MAXITER
        zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
        if zr * zr + zi * zi > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Simple grid: result[i, j] (1-based) corresponds to 0-based row i-1, col j-1.
function simple_grid(nrows, ncols)
    out = Array{UInt16}(undef, nrows, ncols)
    for i in 1:nrows
        y = coord_y(i - 1, nrows)
        for j in 1:ncols
            x = coord_x(j - 1, ncols)
            out[i, j] = count_simple(x, y)
        end
    end
    return out
end

# Fast scalar count: inlined, no sqrt, early exit.
@inline function count_fast(x, y)
    zr = 0.0
    zi = 0.0
    for n in 1:MAXITER
        nr = zr * zr - zi * zi + x
        ni = 2.0 * zr * zi + y
        zr = nr
        zi = ni
        if zr * zr + zi * zi > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Fast version for one block of rows.
# out is indexed [r, j] where r=1..nblock (local), j=1..ncols.
# ys[r] is the y coordinate of that row; xs[j] the x coordinate.
# Parallel over columns: in Julia a column is contiguous, so threads
# write disjoint contiguous slices.
function compute_block_fast!(out, xs, ys)
    nblock, ncols = size(out)
    Threads.@threads for j in 1:ncols
        x = xs[j]
        @inbounds for r in 1:nblock
            out[r, j] = count_fast(x, ys[r])
        end
    end
    return out
end

# Fast grid for arbitrary size, in blocks of rows (small memory).
function fast_grid(nrows, ncols; block_rows = 100)
    out = Array{UInt16}(undef, nrows, ncols)
    xs = [coord_x(j - 1, ncols) for j in 1:ncols]
    for i0 in 1:block_rows:nrows
        i1 = min(i0 + block_rows - 1, nrows)
        nb = i1 - i0 + 1
        ys = [coord_y(i - 1, nrows) for i in i0:i1]
        blk = Array{UInt16}(undef, nb, ncols)
        compute_block_fast!(blk, xs, ys)
        @inbounds for j in 1:ncols
            for r in 1:nb
                out[i0 + r - 1, j] = blk[r, j]
            end
        end
    end
    return out
end

function test_ordering()
    # 3 x 4 pattern test: verify [i, j] indexing / column-major storage.
    pat = Array{UInt16}(undef, 3, 4)
    for i in 1:3, j in 1:4
        pat[i, j] = UInt16(10 * i + j)  # row-major value, e.g. pat[2,3]==23
    end
    @assert pat[1, 1] == 11
    @assert pat[2, 3] == 23
    @assert pat[3, 4] == 34
    @assert pat[1, 4] == 14
    # Column 1 must be contiguous: elements pat[1,1], pat[2,1], pat[3,1].
    @assert pat[:, 1] == UInt16[11, 21, 31]
    # Row-major write order of pat would be 11 12 13 14 21 ...
    vals = UInt16[]
    for i in 1:3
        for j in 1:4
            push!(vals, pat[i, j])
        end
    end
    @assert vals == UInt16[11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34]
    println("ordering test (3x4) passed")
    return nothing
end

function test_small()
    test_ordering()
    s = simple_grid(60, 60)
    f = fast_grid(60, 60)
    @assert size(s) == (60, 60) && size(f) == (60, 60)
    @assert s == f
    println("small 60x60 test passed: simple == fast, threads=$(Threads.nthreads())")
    return nothing
end

function main()
    test_small()

    nrows = 2000
    ncols = 2000
    block_rows = 50  # 50 x 2000 UInt16 = 100k entries, tiny
    xs = [coord_x(j - 1, ncols) for j in 1:ncols]
    total = 0
    zeros_count = 0

    t0 = time()
    open("counts.bin", "w") do io
        for i0 in 1:block_rows:nrows
            i1 = min(i0 + block_rows - 1, nrows)
            nb = i1 - i0 + 1
            ys = [coord_y(i - 1, nrows) for i in i0:i1]
            blk = Array{UInt16}(undef, nb, ncols)
            compute_block_fast!(blk, xs, ys)
            # Write row by row, row 0 (i=1) first, little-endian UInt16.
            # Julia writes UInt16 in native order; on x86_64 that is little-endian.
            for r in 1:nb
                for j in 1:ncols
                    v = blk[r, j]
                    write(io, v)
                    total += 1
                    if v == 0
                        zeros_count += 1
                    end
                end
            end
        end
    end
    seconds = time() - t0
    @assert total == 4_000_000
    area = zeros_count / total * 6.25
    println("full grid: area=$area seconds=$seconds zeros=$zeros_count threads=$(Threads.nthreads())")
    open("results.json", "w") do io
        @printf(io, "{\"area\": %.10f, \"seconds\": %.6f}\n", area, seconds)
    end
    return nothing
end

main()
