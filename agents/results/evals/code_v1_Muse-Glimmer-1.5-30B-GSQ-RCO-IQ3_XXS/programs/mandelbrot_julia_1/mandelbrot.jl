using Printf

const MAXITER = 1000
const NROWS = 2000
const NCOLS = 2000
const BLOCK_ROWS = 100

# Scalar count for one point c = x + i*y. Returns UInt16, 0 if no escape within maxiter.
function count_point(x::Float64, y::Float64, maxiter::Int)::UInt16
    zr = 0.0
    zi = 0.0
    for n in 1:maxiter
        zr, zi = zr * zr - zi * zi + x, 2.0 * zr * zi + y
        if zr * zr + zi * zi > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Simple version: plain loops, returns Matrix{UInt16} indexed [i,j], i=row (1-based), j=col.
function compute_grid_simple(nrows::Int, ncols::Int, maxiter::Int)::Matrix{UInt16}
    out = Matrix{UInt16}(undef, nrows, ncols)
    for i in 1:nrows
        y = 1.25 - 2.5 * (i - 1) / (ncols == 1 ? 1 : nrows - 1)  # row uses nrows-1 denominator
        # Note: denominator for y is (nrows-1), for x is (ncols-1); handled below per j.
        for j in 1:ncols
            x = -2.0 + 2.5 * (j - 1) / (ncols - 1)
            out[i, j] = count_point(x, y, maxiter)
        end
    end
    return out
end

# Fast single row: fills buf[offset+1 .. offset+ncols] (row-major buffer segment).
# Uses active-index list, shrinking as points escape. Compiled loops, no per-point allocation.
function compute_row_fast!(buf::Vector{UInt16}, offset::Int, xs::Vector{Float64}, y::Float64, maxiter::Int)
    ncols = length(xs)
    for j in 1:ncols
        buf[offset + j] = UInt16(0)
    end
    zr = Vector{Float64}(undef, ncols)
    zi = Vector{Float64}(undef, ncols)
    for j in 1:ncols
        zr[j] = 0.0
        zi[j] = 0.0
    end
    active = Vector{Int}(1:ncols)
    nxt = Vector{Int}()
    sizehint!(nxt, ncols)
    for iter in 1:maxiter
        if isempty(active)
            break
        end
        empty!(nxt)
        for idx in active
            x = xs[idx]
            zr_old = zr[idx]
            zi_old = zi[idx]
            nr = zr_old * zr_old - zi_old * zi_old + x
            ni = 2.0 * zr_old * zi_old + y
            zr[idx] = nr
            zi[idx] = ni
            if nr * nr + ni * ni > 4.0
                buf[offset + idx] = UInt16(iter)
            else
                push!(nxt, idx)
            end
        end
        active, nxt = nxt, active
    end
    return nothing
end

# Fast block: rows r0..r1 (1-based, inclusive) into a row-major Vector{UInt16}.
# Threads over rows; each row writes a disjoint segment.
function compute_block_fast(r0::Int, r1::Int, nrows::Int, ncols::Int, maxiter::Int)::Vector{UInt16}
    buf = Vector{UInt16}(undef, (r1 - r0 + 1) * ncols)
    xs = Vector{Float64}(undef, ncols)
    for j in 1:ncols
        xs[j] = -2.0 + 2.5 * (j - 1) / (ncols - 1)
    end
    Threads.@threads for r in r0:r1
        y = 1.25 - 2.5 * (r - 1) / (nrows - 1)
        offset = (r - r0) * ncols
        compute_row_fast!(buf, offset, xs, y, maxiter)
    end
    return buf
end

# Fast full grid for testing: returns Matrix{UInt16} [i,j] built from row-major blocks.
function compute_grid_fast(nrows::Int, ncols::Int, maxiter::Int)::Matrix{UInt16}
    out = Matrix{UInt16}(undef, nrows, ncols)
    for r0 in 1:BLOCK_ROWS:nrows
        r1 = min(r0 + BLOCK_ROWS - 1, nrows)
        buf = compute_block_fast(r0, r1, nrows, ncols, maxiter)
        for r in r0:r1
            row = buf[(r - r0) * ncols + 1:(r - r0) * ncols + ncols]
            for j in 1:ncols
                out[r, j] = row[j]
            end
        end
    end
    return out
end

# --- Tests ---
# 3x4 order test: verify [i,j] indexing against scalar recomputation.
function test_order()
    nrows, ncols = 3, 4
    g = compute_grid_simple(nrows, ncols, MAXITER)
    @assert size(g) == (3, 4)
    for i in 1:nrows, j in 1:ncols
        x = -2.0 + 2.5 * (j - 1) / (ncols - 1)
        y = 1.25 - 2.5 * (i - 1) / (nrows - 1)
        @assert g[i, j] == count_point(x, y, MAXITER) "order mismatch at ($i,$j)"
    end
    println("3x4 order test passed")
end

# 60x60 comparison of simple vs fast.
function test_small_grid()
    simple = compute_grid_simple(60, 60, MAXITER)
    fast = compute_grid_fast(60, 60, MAXITER)
    @assert simple == fast "simple and fast differ on 60x60"
    println("60x60 simple==fast passed")
    return nothing
end

function main()
    test_order()
    test_small_grid()

    zero_count = 0
    total = 0
    t0 = time()
    open("counts.bin", "w") do io
        for r0 in 1:BLOCK_ROWS:NROWS
            r1 = min(r0 + BLOCK_ROWS - 1, NROWS)
            buf = compute_block_fast(r0, r1, NROWS, NCOLS, MAXITER)
            write(io, buf)  # row-major, row 0 first, little-endian UInt16 on this platform
            zero_count += count(x -> x == UInt16(0), buf)
            total += length(buf)
        end
    end
    seconds = time() - t0
    area = (zero_count / total) * 6.25
    @printf("area=%.6f seconds=%.3f zeros=%d total=%d\n", area, seconds, zero_count, total)
    open("results.json", "w") do io
        write(io, "{\"area\": $(area), \"seconds\": $(seconds)}")
    end
    return nothing
end

main()
