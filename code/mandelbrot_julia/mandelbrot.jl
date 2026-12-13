# mandelbrot.jl -- Mandelbrot iteration counts, low-memory blocked algorithm.
#
# Usage: julia mandelbrot.jl <scalar|fast> <N> <maxiter> <blockrows> <out.bin>
#
# Region: x in [-2, 0.5], y in [-1.25, 1.25].
# Layout (row-major output, FIRST ROW = TOP):
#   row i (1..N) -> y = YMAX - (i-1)*dy
#   col j (1..N) -> x = XMIN + (j-1)*dx
# Value: first iteration t at which |z|^2 > 4, or `maxiter` if the orbit
# never escapes (point is in the set). Stored as UInt16, row-major raw binary
# (2 bytes/point -> 8 MB at N=2000).
#
# Memory: only the result Matrix{UInt16} (8 MB at N=2000) plus per-block
# working arrays (~4.5 MB for 50x2000 blocks) ever exist. No full float or
# complex arrays. Threads share the result matrix; each thread writes only
# its own row block (no per-thread copies of the image).

const XMIN, XMAX = -2.0, 0.5
const YMIN, YMAX = -1.25, 1.25
const BAIL = 4.0  # escape radius 2  <=>  |z|^2 > 4

# ---------- reference: plain scalar loops, one point at a time ----------
function mandel_scalar!(img::Matrix{UInt16}, N::Int, maxiter::Int)
    dx = (XMAX - XMIN) / N
    dy = (YMAX - YMIN) / N
    @inbounds for i in 1:N
        cy = YMAX - (i - 1) * dy
        for j in 1:N
            cx = XMIN + (j - 1) * dx
            x = 0.0
            y = 0.0
            k = 0
            for t in 1:maxiter
                x, y = x * x - y * y + cx, 2x * y + cy
                if x * x + y * y > BAIL
                    k = t
                    break
                end
            end
            img[i, j] = k == 0 ? UInt16(maxiter) : UInt16(k)
        end
    end
    return img
end

# ---------- fast: row blocks, compacted list of surviving points ----------
# Per block of `m` rows x N cols: flattened column-major working arrays of
# length m*N (~4.5 MB for 50x2000). Points are removed from the `live` list
# as soon as they escape, so escaped points cost nothing after escape.
function mandel_block!(img::Matrix{UInt16}, cxrow::Vector{Float64},
                       i0::Int, i1::Int, dy, maxiter)
    m = i1 - i0 + 1
    n = length(cxrow)
    nb = m * n
    cys = [YMAX - (i - 1) * dy for i in i0:i1]
    cxp = Vector{Float64}(undef, nb)   # c per flattened point (column-major)
    cyp = Vector{Float64}(undef, nb)
    k = 0
    for b in 1:n
        cb = cxrow[b]
        for a in 1:m
            k += 1
            cxp[k] = cb
            cyp[k] = cys[a]
        end
    end
    zx = zeros(Float64, nb)
    zy = zeros(Float64, nb)
    live = collect(1:nb)          # indices of points not yet escaped
    it = zeros(UInt16, nb)        # escape iteration, 0 = alive until the end
    nlive = nb
    for t in 1:maxiter
        nl = 0
        @inbounds for q in 1:nlive
            p = live[q]
            x = zx[p]
            y = zy[p]
            nx = x * x - y * y + cxp[p]
            ny = 2x * y + cyp[p]
            zx[p] = nx
            zy[p] = ny
            if nx * nx + ny * ny > BAIL
                it[p] = UInt16(t)
            else
                nl += 1
                live[nl] = p
            end
        end
        nlive = nl
        nlive == 0 && break
    end
    @inbounds for b in 1:n
        for a in 1:m
            v = it[(b - 1) * m + a]
            img[i0 + a - 1, b] = v == 0 ? UInt16(maxiter) : v
        end
    end
    return nothing
end

function mandel_blocked!(img::Matrix{UInt16}, N::Int, maxiter::Int, blockrows::Int)
    dx = (XMAX - XMIN) / N
    dy = (YMAX - YMIN) / N
    cxrow = [XMIN + (j - 1) * dx for j in 1:N]   # 16 KB, shared read-only
    tasks = Vector{Tuple{Int,Int}}()
    s = 1
    while s <= N
        e = min(s + blockrows - 1, N)
        push!(tasks, (s, e))
        s = e + 1
    end
    Threads.@threads for tk in tasks
        mandel_block!(img, cxrow, tk[1], tk[2], dy, maxiter)
    end
    return img
end

function in_set_count(img::Matrix{UInt16}, maxiter::Int)
    c = 0
    m = UInt16(maxiter)
    @inbounds for v in img
        c += (v == m)
    end
    return c
end

function main()
    length(ARGS) == 5 ||
        error("usage: julia mandelbrot.jl <scalar|fast> <N> <maxiter> <blockrows> <out.bin>")
    mode = ARGS[1]
    N = parse(Int, ARGS[2])
    maxiter = parse(Int, ARGS[3])
    blockrows = parse(Int, ARGS[4])
    outfile = ARGS[5]
    img = Matrix{UInt16}(undef, N, N)
    if mode == "scalar"
        t = @elapsed mandel_scalar!(img, N, maxiter)
        println("scalar_time_s=", t)
    elseif mode == "fast"
        t1 = @elapsed mandel_blocked!(img, N, maxiter, blockrows)  # first call: includes compile
        t2 = @elapsed mandel_blocked!(img, N, maxiter, blockrows)  # second call: no compile
        println("fast_time_with_compile_s=", t1)
        println("fast_time_no_compile_s=", t2)
    else
        error("mode must be 'scalar' or 'fast'")
    end
    total = N * N
    nin = in_set_count(img, maxiter)
    region = (XMAX - XMIN) * (YMAX - YMIN)
    println("N=", N, " maxiter=", maxiter, " blockrows=", blockrows, " threads=", Threads.nthreads())
    println("in_set_points=", nin, " / ", total)
    println("area_estimate=", region * nin / total)
    open(outfile, "w") do io
        for i in 1:N                      # row-major, row 1 = top
            write(io, img[i, :])
        end
    end
    println("wrote=", outfile)
end

main()
