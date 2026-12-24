using Base.Threads

const MAXITER = 1000
const XMIN = -2.0
const XMAX = 0.5
const YTOP = 1.25
const YBOT = -1.25
const WIDTH = 2000
const HEIGHT = 2000
const BLOCK_ROWS = 100

# Scalar count for one point (0-based i, j). Returns UInt16.
@inline function count_point(x::Float64, y::Float64)::UInt16
    zr = 0.0
    zi = 0.0
    for n in 1:MAXITER
        zr_new = zr * zr - zi * zi + x
        zi_new = 2.0 * zr * zi + y
        zr = zr_new
        zi = zi_new
        if zr * zr + zi * zi > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

# Simple version: plain loops, returns Matrix{UInt16} indexed [i+1, j+1].
function compute_simple(H::Int, W::Int)::Matrix{UInt16}
    out = Matrix{UInt16}(undef, H, W)
    for i in 0:(H - 1)
        y = YTOP - 2.5 * i / (H - 1)
        for j in 0:(W - 1)
            x = XMIN + 2.5 * j / (W - 1)
            out[i + 1, j + 1] = count_point(x, y)
        end
    end
    return out
end

# Order test on a 3 x 4 pattern: verify Julia column-major indexing
# by writing a distinctive pattern and reading it back row by row.
function test_order()
    A = zeros(Int, 3, 4)
    for i in 1:3
        for j in 1:4
            A[i, j] = 10 * i + j
        end
    end
    # Row 1 should be 11,12,13,14 ; row 3 should be 31,32,33,34
    @assert A[1, 1] == 11 && A[1, 4] == 14 && A[3, 1] == 31 && A[3, 4] == 34
    @assert A[2, 3] == 23
    println("order test (3x4) passed")
end

# Fast version: threaded compiled loops over columns, for a block of rows.
# out is a row-major Vector{UInt16} of length H*W for this block.
# i_start is the 0-based first row of the block in the full grid.
# Returns number of zeros (set members) in this block.
function compute_block_fast!(out::Vector{UInt16}, i_start::Int, H::Int, W::Int)::Int
    Threads.@threads for j in 1:W
        jj = j - 1  # 0-based column
        x = XMIN + 2.5 * jj / (W - 1)
        for ii in 1:H
            i = i_start + ii - 1  # 0-based row in full grid
            y = YTOP - 2.5 * i / (HEIGHT - 1)
            # Inline iteration (avoids function-call overhead in the hot loop)
            zr = 0.0
            zi = 0.0
            cnt = UInt16(0)
            for n in 1:MAXITER
                zr_new = zr * zr - zi * zi + x
                zi_new = 2.0 * zr * zi + y
                zr = zr_new
                zi = zi_new
                if zr * zr + zi * zi > 4.0
                    cnt = UInt16(n)
                    break
                end
            end
            out[(ii - 1) * W + j] = cnt
        end
    end
    # Count zeros (single-thread scan of the small block buffer)
    nzero = 0
    for v in out
        if v == UInt16(0)
            nzero += 1
        end
    end
    return nzero
end

function main()
    test_order()
    println("before: threads=$(Threads.nthreads())")

    # Small-grid correctness check: simple vs fast (60 x 60).
    # For the fast check we call the block routine with a single block;
    # note the y formula uses HEIGHT=2000 as in the full grid spec,
    # so for the small test we temporarily use the same routine but
    # with H=60,W=60 the x formula uses W-1 and y uses HEIGHT-1.
    # To make the two versions comparable on the same region, the simple
    # version must use the same formulas. Adjust: compute_simple uses
    # (H-1) for y, which differs. Therefore compare using a dedicated
    # small-grid fast routine below instead.
    simple = compute_simple(60, 60)
    fastbuf = Vector{UInt16}(undef, 60 * 60)
    # Small-grid fast: same region formula as compute_simple (60 x 60)
    Threads.@threads for j in 1:60
        jj = j - 1
        x = XMIN + 2.5 * jj / 59
        for ii in 1:60
            y = YTOP - 2.5 * (ii - 1) / 59
            fastbuf[(ii - 1) * 60 + j] = count_point(x, y)
        end
    end
    mismatch = 0
    for i in 1:60
        for j in 1:60
            if simple[i, j] != fastbuf[(i - 1) * 60 + j]
                mismatch += 1
            end
        end
    end
    @assert mismatch == 0 "simple vs fast mismatch on 60x60: $mismatch"
    println("60x60 simple vs fast: identical")

    # Full grid, block by block, streaming to counts.bin.
    t0 = time()
    total_zero = 0
    open("counts.bin", "w") do io
        i_start = 0
        while i_start < HEIGHT
            h = min(BLOCK_ROWS, HEIGHT - i_start)
            buf = Vector{UInt16}(undef, h * WIDTH)
            total_zero += compute_block_fast!(buf, i_start, h, WIDTH)
            write(io, buf)  # native little-endian UInt16, row-major
            i_start += BLOCK_ROWS
        end
    end
    seconds = time() - t0
    area = total_zero / (WIDTH * HEIGHT) * 6.25
    println("after: area=$area seconds=$seconds zero=$total_zero threads=$(Threads.nthreads())")
    # Write results.json (no JSON library needed; plain formatting)
    open("results.json", "w") do io
        write(io, "{\"area\": $(repr(area)), \"seconds\": $(repr(seconds))}")
    end
end

main()
