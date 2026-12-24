# Mandelbrot set: simple loop version, fast (threaded, blocked) version, output files.
# Run with:  julia -t 4 mandelbrot.jl

const MAXIT  = 1000          # maximum number of steps
const NROWS  = 2000          # rows i
const NCOLS  = 2000          # columns j
const BLOCKR = 250           # rows per block (keeps temporaries small)

# ---------------------------------------------------------------- coordinates
# x = -2 + 2.5*j/(ncols-1),  y = 1.25 - 2.5*i/(nrows-1);  row 0 is the top.
@inline xcoord(j, ncols) = -2.0 + 2.5 * j / (ncols - 1)
@inline ycoord(i, nrows) = 1.25 - 2.5 * i / (nrows - 1)

# ------------------------------------------------------- 0. storage order test
# Julia arrays are column major: A[i, j] with the ROW index first.
function order_test()
    A = Matrix{Int}(undef, 3, 4)                 # 3 rows, 4 columns
    for i in 1:3, j in 1:4
        A[i, j] = 10 * (i - 1) + j               # row-major pattern 1..4 / 11..14 / 21..24
    end
    ok = size(A) == (3, 4) &&
         A[1, 1] == 1 && A[1, 4] == 4 &&
         A[2, 1] == 11 && A[3, 4] == 24
    # in memory the elements sit column by column
    storage = [vec(A)[k] for k in 1:12]        # column-major memory order
    expect  = [1, 11, 21, 2, 12, 22, 3, 13, 23, 4, 14, 24]
    ok &= storage == expect
    # row 0 must be the top: y decreases with i, x increases with j
    ok &= ycoord(0, NROWS) ≈ 1.25 && ycoord(NROWS - 1, NROWS) ≈ -1.25 &&
          xcoord(0, NCOLS) ≈ -2.0 && xcoord(NCOLS - 1, NCOLS) ≈ 0.5
    # writing a row view must write the elements of that row in column order
    tmp = tempname()
    open(tmp, "w") do io
        for i in 1:size(A, 1)
            write(io, view(A, i, :))             # a row of a column-major matrix
        end
    end
    back = Matrix{Int}(undef, 3, 4)
    open(tmp, "r") do io
        for i in 1:3
            read!(io, view(back, i, :))
        end
    end
    rm(tmp)
    ok &= back == A
    println("order test (3x4): ", ok ? "PASS" : "FAIL")
    ok || error("storage order test failed")
    return ok
end

# ------------------------------------------------- 1. simple version (loops)
# Plain scalar loops. counts[i, j] = first n with |z_n| > 2, 0 if never.
function mandel_simple!(counts::Matrix{UInt16}, i0, i1, j0, j1,
                        nrows::Int, ncols::Int, maxit::Int; ioff = 0, joff = 0)
    dx = 2.5 / (ncols - 1)
    dy = 2.5 / (nrows - 1)
    for i in i0:i1
        y = 1.25 - dy * i
        for j in j0:j1
            x = -2.0 + dx * j
            zr = 0.0
            zi = 0.0
            c = UInt16(0)
            for n in 1:maxit
                nr = zr * zr - zi * zi + x
                ni = 2.0 * zr * zi + y
                zr = nr
                zi = ni
                if nr * nr + ni * ni > 4.0
                    c = UInt16(n)
                    break
                end
            end
            counts[i + 1 - ioff, j + 1 - joff] = c
        end
    end
    return counts
end

# --------------------------------------- 2. fast version (blocked + threads)
# Works on BLOCKR rows at a time; temporaries only for one block.
function mandel_fast!(counts::Matrix{UInt16}, maxit::Int, blockrows::Int)
    nrows, ncols = size(counts)
    br = min(blockrows, nrows)
    m  = br * ncols                          # points of one block
    dx = 2.5 / (ncols - 1)
    dy = 2.5 / (nrows - 1)

    xbuf = Vector{Float64}(undef, m)
    ybuf = Vector{Float64}(undef, m)
    zrb  = Vector{Float64}(undef, m)
    zib  = Vector{Float64}(undef, m)
    cb   = Vector{UInt16}(undef, m)
    act  = Vector{Int32}(undef, m)
    xs   = Vector{Float64}(undef, ncols)
    for j in 0:ncols-1
        xs[j+1] = -2.0 + dx * j
    end

    for i0 in 0:blockrows:nrows-1
        i1 = min(i0 + br, nrows) - 1
        nb = (i1 - i0 + 1) * ncols
        # fill the block
        @inbounds for i in i0:i1
            y = 1.25 - dy * i
            b = (i - i0) * ncols
            for j in 0:ncols-1
                k = b + j + 1
                xbuf[k] = xs[j+1]
                ybuf[k] = y
                zrb[k]  = 0.0
                zib[k]  = 0.0
                cb[k]   = UInt16(0)
                act[k]  = Int32(k)
            end
        end
        # iterate: every step only the points that have not escaped yet
        len = nb
        for it in 1:maxit
            len == 0 && break
            Threads.@threads for p in 1:len
                @inbounds begin
                    idx = act[p]
                    zr = zrb[idx]
                    zi = zib[idx]
                    nr = zr * zr - zi * zi + xbuf[idx]
                    ni = 2.0 * zr * zi + ybuf[idx]
                    zrb[idx] = nr
                    zib[idx] = ni
                    if nr * nr + ni * ni > 4.0
                        cb[idx] = UInt16(it)
                        act[p] = Int32(0)      # mark as escaped
                    end
                end
            end
            # squeeze out the escaped points (serial, cheap, keeps act ordered)
            w = 0
            for p in 1:len
                a = act[p]
                if a != 0
                    w += 1
                    act[w] = a
                end
            end
            len = w
        end
        # survivors keep count 0
        @inbounds for i in i0:i1
            b = (i - i0) * ncols
            for j in 0:ncols-1
                counts[i+1, j+1] = cb[b + j + 1]
            end
        end
    end
    return counts
end

# ------------------------------------------------------------- 3. small test
function small_test()
    n = 60
    a = zeros(UInt16, n, n)
    mandel_simple!(a, 0, n-1, 0, n-1, n, n, MAXIT)          # plain loops
    b = zeros(UInt16, n, n)
    mandel_fast!(b, MAXIT, 17)                              # blocked + threads
    same = a == b
    nz   = count(iszero, a)
    println("small grid $(n)x$(n): identical = ", same,
            ", points of the set = ", nz,
            ", max count = ", maximum(a), ", sum = ", sum(a))
    same || error("simple and fast versions differ on the small grid")
    return a
end

# ------------------------------- 3b. simple vs fast on full-grid coordinates
# Checks the block boundaries and the full-grid mapping (denominator 1999).
function crosscheck(counts::Matrix{UInt16})
    ref  = zeros(UInt16, 40, 40)
    mandel_simple!(ref, 240, 279, 300, 339, NROWS, NCOLS, MAXIT; ioff = 240, joff = 300)
    part = view(counts, 241:280, 301:340)
    ok   = ref == part
    ref2  = zeros(UInt16, 25, 30)
    mandel_simple!(ref2, 1975, 1999, 1970, 1999, NROWS, NCOLS, MAXIT; ioff = 1975, joff = 1970)
    ok &= ref2 == view(counts, 1976:2000, 1971:2000)
    println("cross-check on full grid coordinates: ", ok ? "PASS" : "FAIL")
    ok || error("blocked fast version differs from the simple version")
    return ok
end

# ----------------------------------------------------------- 4. full grid
function full_grid()
    counts = mandel_fast!(zeros(UInt16, NROWS, NCOLS), MAXIT, BLOCKR)
    return counts
end

function main()
    order_test()
    small_test()

    t0 = time()
    counts = full_grid()
    secs = time() - t0
    crosscheck(counts)

    nzero = count(iszero, counts)
    area  = nzero / (NROWS * NCOLS) * 6.25

    # counts.bin: unsigned 16 bit, little endian, row after row
    path = joinpath(@__DIR__, "counts.bin")
    open(path, "w") do io
        for i in 1:NROWS
            write(io, view(counts, i, :))       # one row, columns in order
        end
    end
    println("wrote ", path, " (", filesize(path), " bytes)")

    open(joinpath(@__DIR__, "results.json"), "w") do io
        println(io, "{\"area\": ", area, ", \"seconds\": ", secs, "}")
    end
    println("fast version full grid: ", round(secs; digits = 2), " s")
    println("points of the set: ", nzero, "  area = ", round(area; digits = 4))
end

main()