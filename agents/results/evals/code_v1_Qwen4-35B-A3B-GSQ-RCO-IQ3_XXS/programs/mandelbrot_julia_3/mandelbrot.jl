# mandelbrot.jl -- Mandelbrot escape counts, standard library only.
# Run as:  julia -t 4 mandelbrot.jl
#
# Grid: 2000 rows i, 2000 columns j, both from 0.
#   x = -2 + 2.5 * j / 1999        (row 0 is the top)
#   y =  1.25 - 2.5 * i / 1999
# Count = first n in 1..1000 with |z| > 2, else 0.

using Printf

const NX = 2000          # columns of the full grid
const NY = 2000          # rows of the full grid
const MAXIT = 1000
const XMIN = -2.0
const XSPAN = 2.5
const YTOP = 1.25
const YSPAN = 2.5

# ---------- simple version: complex numbers, plain loops ----------
function simple_count(x::Float64, y::Float64, maxit::Int)::UInt16
    c = ComplexF64(x, y)
    z = ComplexF64(0.0, 0.0)
    for n in 1:maxit
        z = z * z + c
        if abs2(z) > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

function simple_grid!(out::Matrix{UInt16}, nrows::Int, ncols::Int, maxit::Int)
    for i in 0:nrows-1, j in 0:ncols-1
        x = XMIN + XSPAN * j / (ncols - 1)
        y = YTOP - YSPAN * i / (nrows - 1)
        out[i+1, j+1] = simple_count(x, y, maxit)
    end
end

# ---------- fast version: scalar real arithmetic, compiled loop ----------
@inline function fast_count(x::Float64, y::Float64, maxit::Int)::UInt16
    zr = 0.0
    zi = 0.0
    for n in 1:maxit
        t = zr * zr - zi * zi + x
        zi = 2.0 * zr * zi + y
        zr = t
        if zr * zr + zi * zi > 4.0
            return UInt16(n)
        end
    end
    return UInt16(0)
end

function fast_grid!(out::Matrix{UInt16}, nrows::Int, ncols::Int, maxit::Int)
    for i in 0:nrows-1, j in 0:ncols-1
        x = XMIN + XSPAN * j / (ncols - 1)
        y = YTOP - YSPAN * i / (nrows - 1)
        out[i+1, j+1] = fast_count(x, y, maxit)
    end
end

# ---------- row/column order test on a 3 x 4 pattern ----------
function test_order()
    A = Matrix{Int}(undef, 3, 4)          # 3 rows, 4 columns
    for i in 0:2, j in 0:3
        A[i+1, j+1] = 10 * i + j          # first index = row
    end
    @assert A[1, 1] == 0 && A[2, 1] == 10 && A[1, 2] == 1 && A[3, 4] == 23
    # first index is the row, second is the column
    @assert size(A, 1) == 3 && size(A, 2) == 4
    # row-after-row extraction must match a row-major flat layout
    flat = Vector{Int}(undef, 12)
    k = 0
    for i in 0:2, j in 0:3
        k += 1
        flat[k] = A[i+1, j+1]
    end
    @assert flat == [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23]
    # grid mapping: corner points of a 3 x 4 grid
    x00 = XMIN + XSPAN * 0 / 3; y00 = YTOP - YSPAN * 0 / 2   # i=0, j=0 -> top left
    x13 = XMIN + XSPAN * 3 / 3; y13 = YTOP - YSPAN * 2 / 2   # i=2, j=3 -> bottom right
    @assert x00 == -2.0 && y00 == 1.25
    @assert x13 == 0.5 && y13 == -1.25
    G = Matrix{UInt16}(undef, 3, 4)
    simple_grid!(G, 3, 4, MAXIT)
    @assert G[1, 1] == 1     # c = -2 + 1.25i escapes at once
    @assert G[3, 4] == 2     # c = 0.5 - 1.25i escapes at step 2
    println("order test ok (3 x 4)")
end

# ---------- fast full grid: flat row-major buffer, threaded row blocks ----------
const BLOCK_ROWS = 25

function fill_block!(flat::Vector{UInt16}, xs::Vector{Float64},
                     i0::Int, i1::Int, ncols::Int, maxit::Int)
    for i in i0:i1-1
        y = YTOP - YSPAN * i / (NY - 1)
        base = i * ncols
        for j in 0:ncols-1
            flat[base + j + 1] = fast_count(xs[j+1], y, maxit)
        end
    end
end

function fast_full!(flat::Vector{UInt16}, maxit::Int)
    ncols = NX
    nrows = NY
    xs = Vector{Float64}(undef, ncols)
    for j in 0:ncols-1
        xs[j+1] = XMIN + XSPAN * j / (ncols - 1)
    end
    nblocks = cdiv(nrows, BLOCK_ROWS)
    Threads.@threads for b in 1:nblocks
        i0 = (b - 1) * BLOCK_ROWS
        i1 = min(nrows, i0 + BLOCK_ROWS)
        fill_block!(flat, xs, i0, i1, ncols, maxit)
    end
end

function cdiv(a::Int, b::Int)
    return (a + b - 1) ÷ b
end

# ---------- small grid cross-check ----------
function test_small()
    n = 60
    a = Matrix{UInt16}(undef, n, n)
    b = Matrix{UInt16}(undef, n, n)
    simple_grid!(a, n, n, MAXIT)
    fast_grid!(b, n, n, MAXIT)
    @assert a == b
    n_in = sum(a .== UInt16(0))
    println("small grid ok: $(n)x$(n), identical counts, in-set points = $(n_in)")
    return n_in
end

function main()
    test_order()
    test_small()

    total = NX * NY
    flat = Vector{UInt16}(undef, total)          # 8 MB only
    secs = @elapsed fast_full!(flat, MAXIT)

    in_set = 0
    for k in 1:total
        in_set += (flat[k] == 0)
    end
    area = 6.25 * in_set / total

    # counts.bin: UInt16, little endian, row after row
    if Sys.ENDIAN_BOM != 0x04030201
        for k in 1:total
            flat[k] = bswap(flat[k])
        end
    end
    open("counts.bin", "w") do io
        write(io, flat)
    end
    @assert stat("counts.bin").size == 8_000_000

    open("results.json", "w") do io
        Printf.format(io, Printf.Format("{\"area\": %.12f, \"seconds\": %.6f}\n"), area, secs)
    end

    println("threads = $(Threads.nthreads()), seconds = $(round(secs; digits = 2)), area = $(round(area; digits = 4))")
end

main()