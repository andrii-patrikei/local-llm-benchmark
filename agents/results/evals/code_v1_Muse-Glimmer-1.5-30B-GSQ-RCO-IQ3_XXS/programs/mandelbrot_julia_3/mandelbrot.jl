using Printf

const MAXIT = 1000
const H = 2000
const W = 2000

# Point coordinates for row i (0-based), column j (0-based) on an N x N grid.
function coords(i::Int, j::Int, N::Int)
    x = -2.0 + 2.5 * j / (N - 1)
    y = 1.25 - 2.5 * i / (N - 1)
    return x, y
end

# Simple version: plain scalar loops, no optimisation tricks.
function count_simple(x::Float64, y::Float64)
    zx = 0.0
    zy = 0.0
    for n in 1:MAXIT
        # z = z^2 + c
        nx = zx * zx - zy * zy + x
        ny = 2.0 * zx * zy + y
        zx = nx
        zy = ny
        if zx * zx + zy * zy > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Simple grid. Result is indexed [i+1, j+1]: row 1 is top, column 1 is left.
function compute_grid_simple(N::Int)
    grid = Matrix{UInt16}(undef, N, N)
    for i in 0:(N - 1)
        for j in 0:(N - 1)
            x, y = coords(i, j, N)
            grid[i + 1, j + 1] = count_simple(x, y)
        end
    end
    return grid
end

# Fast version for one row: keep only still-active points, compacting in place.
# Returns a Vector{UInt16} of length W, in column order j=0..W-1.
function compute_row_fast(i::Int)
    counts = Vector{UInt16}(undef, W)
    # Active indices (1-based columns) and their current z values, aligned.
    idx = Vector{Int}(undef, W)
    zx = zeros(Float64, W)
    zy = zeros(Float64, W)
    for j in 1:W
        idx[j] = j
    end
    m = W
    cy = 1.25 - 2.5 * i / (H - 1)
    for n in 1:MAXIT
        m == 0 && break
        w = 0
        for k in 1:m
            j = idx[k]
            x = -2.0 + 2.5 * (j - 1) / (W - 1)
            ax = zx[k]
            ay = zy[k]
            nx = ax * ax - ay * ay + x
            ny = 2.0 * ax * ay + cy
            if nx * nx + ny * ny > 4.0
                counts[j] = UInt16(n)
            else
                w += 1
                idx[w] = j
                zx[w] = nx
                zy[w] = ny
            end
        end
        m = w
    end
    # Any still-active points belong to the set.
    for k in 1:m
        counts[idx[k]] = UInt16(0)
    end
    return counts
end

# Fast grid for testing on a small N: compute each row with the same active
# method, but with the coordinates of an N x N grid. Returns [i+1, j+1].
function compute_grid_fast(N::Int)
    grid = Matrix{UInt16}(undef, N, N)
    for i in 0:(N - 1)
        cy = 1.25 - 2.5 * i / (N - 1)
        counts = Vector{UInt16}(undef, N)
        idx = Vector{Int}(undef, N)
        zx = zeros(Float64, N)
        zy = zeros(Float64, N)
        for j in 1:N
            idx[j] = j
        end
        m = N
        for n in 1:MAXIT
            m == 0 && break
            w = 0
            for k in 1:m
                j = idx[k]
                x = -2.0 + 2.5 * (j - 1) / (N - 1)
                ax = zx[k]
                ay = zy[k]
                nx = ax * ax - ay * ay + x
                ny = 2.0 * ax * ay + cy
                if nx * nx + ny * ny > 4.0
                    counts[j] = UInt16(n)
                else
                    w += 1
                    idx[w] = j
                    zx[w] = nx
                    zy[w] = ny
                end
            end
            m = w
        end
        for k in 1:m
            counts[idx[k]] = UInt16(0)
        end
        for j in 1:N
            grid[i + 1, j] = counts[j]
        end
    end
    return grid
end

function main()
    # --- Order test on a 3 x 4 pattern (row-major vs column-major) ---
    # A matrix indexed [i+1, j+1] written row-by-row must reproduce
    # grid[1,1], grid[1,2], grid[1,3], grid[1,4], grid[2,1], ...
    pat = Matrix{UInt16}(undef, 3, 4)
    for i in 0:2
        for j in 0:3
            pat[i + 1, j + 1] = UInt16(10 * i + j + 1)
        end
    end
    rowmajor = UInt16[]
    for i in 1:3
        for j in 1:4
            push!(rowmajor, pat[i, j])
        end
    end
    @assert rowmajor == UInt16[1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24]
    # And the corner counts of a small grid must match the scalar function.
    g3 = compute_grid_simple(4)
    for (i, j) in [(0, 0), (0, 3), (3, 0), (3, 3)]
        x, y = coords(i, j, 4)
        @assert g3[i + 1, j + 1] == count_simple(x, y)
    end
    println("3x4 order test passed")

    # --- Small-grid test: simple vs fast ---
    Nsmall = 60
    g_simple = compute_grid_simple(Nsmall)
    g_fast = compute_grid_fast(Nsmall)
    @assert g_simple == g_fast
    println("60x60 simple vs fast: identical")

    # --- Full grid, block by block, threaded rows within a block ---
    BLOCK = 50
    zero_count = 0
    seconds = 0.0
    open("counts.bin", "w") do io
        t0 = time()
        for block_start in 0:BLOCK:(H - 1)
            block_rows = min(BLOCK, H - block_start)
            block = Vector{Vector{UInt16}}(undef, block_rows)
            Threads.@threads for r in 1:block_rows
                block[r] = compute_row_fast(block_start + r - 1)
            end
            for r in 1:block_rows
                row = block[r]
                # Write the row in column order, little endian (UInt16 on
                # this platform is little endian; write byte-wise to be safe).
                for v in row
                    write(io, UInt8(v & 0xFF))
                    write(io, UInt8(v >> 8))
                end
                zero_count += count(v -> v == UInt16(0), row)
            end
        end
        seconds = time() - t0
    end

    area = zero_count / (H * W) * 6.25
    @printf("area=%.6f seconds=%.3f zero=%d\n", area, seconds, zero_count)
    @assert 1.50 <= area <= 1.52
    open("results.json", "w") do io
        @printf(io, "{\"area\": %.6f, \"seconds\": %.3f}", area, seconds)
    end
end

main()
