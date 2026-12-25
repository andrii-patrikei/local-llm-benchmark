# Mandelbrot counts: double precision, plain simple version + fast threaded version.
# Grid: row i (0-based, top first), column j (0-based):
#   x = -2 + 2.5*j/1999,  y = 1.25 - 2.5*i/1999
# Count: first n (1..1000) with |z| > 2 after z = z^2 + c starting from z = 0,
# or 0 if never within 1000 steps. Results are stored flat, row-major
# (index = i*ncols + j, 0-based), which matches the file order.

const MAXITER = 1000
const X0 = -2.0
const Y0 = 1.25
const SCALE = 2.5

function point_xy(i::Int, j::Int, nrows::Int, ncols::Int)
    x = X0 + SCALE * j / (ncols - 1)
    y = Y0 - SCALE * i / (nrows - 1)
    return x, y
end

# Simple version: plain loops, scalar real/imaginary parts.
function escape_count_simple(x::Float64, y::Float64) :: UInt16
    zr = 0.0
    zi = 0.0
    for n in 1:MAXITER
        zr_new = zr * zr - zi * zi + x
        zi = 2.0 * zr * zi + y
        zr = zr_new
        if zr * zr + zi * zi > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

function grid_simple(nrows::Int, ncols::Int) :: Vector{UInt16}
    out = Vector{UInt16}(undef, nrows * ncols)
    for i in 0:(nrows - 1)
        for j in 0:(ncols - 1)
            x, y = point_xy(i, j, nrows, ncols)
            out[i * ncols + j + 1] = escape_count_simple(x, y)
        end
    end
    return out
end

# Fast version: compiled scalar loop, parallelised over the flat block index
# with Threads.@threads. The block is a flat row-major Vector{UInt16},
# so it can be written to the file directly, and only one block is kept.
function compute_block_fast!(out::Vector{UInt16}, first_row::Int, nrows_block::Int, ncols::Int, nrows_total::Int)
    Threads.@threads for k in 1:length(out)
        idx = k - 1                      # 0-based flat index in block
        i = first_row + div(idx, ncols) # global row, 0-based
        j = idx % ncols                 # column, 0-based
        x = X0 + SCALE * j / (ncols - 1)
        y = Y0 - SCALE * i / (nrows_total - 1)
        zr = 0.0
        zi = 0.0
        count = UInt16(0)
        for n in 1:MAXITER
            zr_new = zr * zr - zi * zi + x
            zi = 2.0 * zr * zi + y
            zr = zr_new
            if zr * zr + zi * zi > 4.0
                count = UInt16(n)
                break
            end
        end
        out[k] = count
    end
    return out
end

function grid_fast(nrows::Int, ncols::Int) :: Vector{UInt16}
    out = Vector{UInt16}(undef, nrows * ncols)
    compute_block_fast!(out, 0, nrows, ncols, nrows)
    return out
end

function test_order_3x4()
    # Julia arrays are column-major; our flat row-major storage must be checked:
    # flat[1] must be (i=0,j=0), flat[cols+1] must be (i=1,j=0), etc.
    vals = grid_simple(3, 4)
    @assert length(vals) == 12
    for i in 0:2, j in 0:3
        x, y = point_xy(i, j, 3, 4)
        @assert vals[i * 4 + j + 1] == escape_count_simple(x, y)
    end
    # Corner coordinates are unambiguous: (0,0) is x=-2, y=1.25 (top-left),
    # (2,3) is x=0.5, y=-1.25 (bottom-right).
    @assert point_xy(0, 0, 3, 4) == (-2.0, 1.25)
    @assert point_xy(2, 3, 3, 4) == (0.5, -1.25)
    println("3x4 order test passed")
end

function test_small_grid()
    a = grid_simple(60, 60)
    b = grid_fast(60, 60)
    @assert a == b
    println("60x60 simple vs fast: identical ($(sum(a .== 0)) interior points)")
end

function main()
    test_order_3x4()
    test_small_grid()

    nrows, ncols = 2000, 2000
    block_rows = 25                      # 25*2000 UInt16 = 50,000 values, ~100 KiB
    nzero = 0
    t0 = time()
    open("counts.bin", "w") do io
        for first_row in 0:block_rows:(nrows - 1)
            nr = min(block_rows, nrows - first_row)
            block = Vector{UInt16}(undef, nr * ncols)
            compute_block_fast!(block, first_row, nr, ncols, nrows)
            nzero += count(==(UInt16(0)), block)
            write(io, block)             # little-endian UInt16, row-major
        end
    end
    seconds = time() - t0
    area = nzero / (nrows * ncols) * 6.25
    println("full grid: area=$area seconds=$seconds zero=$nzero")
    open("results.json", "w") do io
        write(io, "{\"area\": $area, \"seconds\": $seconds}")
    end
end

main()
