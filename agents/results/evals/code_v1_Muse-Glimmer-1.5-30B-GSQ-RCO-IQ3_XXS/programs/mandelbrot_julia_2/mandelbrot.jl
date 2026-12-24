# Mandelbrot counts in double precision, stdlib only.
# Grid: x = -2 + 2.5*j/1999, y = 1.25 - 2.5*i/1999, i,j from 0.
# Count: first n in 1..1000 with |z|>2 after z=z^2+c starting z=0, else 0.

const MAXITER = 1000

function count_simple(x::Float64, y::Float64, maxiter::Int = MAXITER)::UInt16
    zr = 0.0
    zi = 0.0
    for n in 1:maxiter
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

# Fast single point: same arithmetic, inlined loop.
@inline function count_fast(x::Float64, y::Float64, maxiter::Int)::UInt16
    zr = 0.0
    zi = 0.0
    for n in 1:maxiter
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

function xs_grid(ncols::Int)::Vector{Float64}
    [ -2.0 + 2.5 * j / (ncols - 1) for j in 0:(ncols - 1) ]
end

function ys_grid(nrows::Int)::Vector{Float64}
    [ 1.25 - 2.5 * i / (nrows - 1) for i in 0:(nrows - 1) ]
end

function compute_grid_simple(nrows::Int, ncols::Int, maxiter::Int = MAXITER)::Matrix{UInt16}
    xs = xs_grid(ncols)
    ys = ys_grid(nrows)
    out = Matrix{UInt16}(undef, nrows, ncols)
    for i in 1:nrows
        y = ys[i]
        for j in 1:ncols
            out[i, j] = count_simple(xs[j], y, maxiter)
        end
    end
    return out
end

function compute_grid_fast(nrows::Int, ncols::Int, maxiter::Int = MAXITER)::Matrix{UInt16}
    xs = xs_grid(ncols)
    ys = ys_grid(nrows)
    out = Matrix{UInt16}(undef, nrows, ncols)
    # Linear index k: i = div(k-1, ncols)+1, j = rem(k-1, ncols)+1 (row-major decode)
    Threads.@threads for k in 1:(nrows * ncols)
        i = div(k - 1, ncols) + 1
        j = rem(k - 1, ncols) + 1
        out[i, j] = count_fast(xs[j], ys[i], maxiter)
    end
    return out
end

function compute_block_fast(xs::Vector{Float64}, y0::Int, nrows_block::Int, maxiter::Int)::Matrix{UInt16}
    # Rows y0 .. y0+nrows_block-1 (0-based), all columns.
    ncols = length(xs)
    out = Matrix{UInt16}(undef, nrows_block, ncols)
    Threads.@threads for k in 1:(nrows_block * ncols)
        bi = div(k - 1, ncols) + 1          # 1-based within block
        j = rem(k - 1, ncols) + 1
        i0 = y0 + bi - 1                    # 0-based global row
        y = 1.25 - 2.5 * i0 / 1999.0
        out[bi, j] = count_fast(xs[j], y, maxiter)
    end
    return out
end

function main()
    # --- Order test: 3 rows x 4 columns ---
    A = Matrix{Int}(undef, 3, 4)
    for i in 1:3, j in 1:4
        A[i, j] = i * 10 + j
    end
    seq = Int[]
    for i in 1:3
        for j in 1:4
            push!(seq, A[i, j])
        end
    end
    @assert seq == [11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34]
    println("order test 3x4 passed")

    # --- Small grid: simple vs fast ---
    simple = compute_grid_simple(60, 60)
    fast = compute_grid_fast(60, 60)
    @assert simple == fast
    println("small grid 60x60 simple == fast")

    # Warm up / compile fast kernel on small grid already done.
    # --- Full grid in blocks ---
    nrows = 2000
    ncols = 2000
    block_rows = 50
    xs = xs_grid(ncols)
    zero_count = 0
    t0 = time()
    open("counts.bin", "w") do io
        for start in 0:block_rows:(nrows - 1)
            nb = min(block_rows, nrows - start)
            block = compute_block_fast(xs, start, nb, MAXITER)
            for r in 1:nb
                write(io, block[r, :])
            end
            zero_count += count(x -> x == UInt16(0), block)
        end
    end
    seconds = time() - t0
    area = (zero_count / (nrows * ncols)) * 6.25
    println("area=$area seconds=$seconds zero=$zero_count threads=$(Threads.nthreads())")
    # Write results.json (only stdlib; manual formatting).
    open("results.json", "w") do io
        write(io, "{\"area\": $(repr(area)), \"seconds\": $(repr(seconds))}")
    end
end

main()
