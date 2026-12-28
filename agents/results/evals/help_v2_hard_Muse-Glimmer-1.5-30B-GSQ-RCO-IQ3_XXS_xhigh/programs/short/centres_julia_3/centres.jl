using Printf

# ---------------------------------------------------------------------------
# Small 3 x 4 pattern test: Julia arrays are column-major, but indexing is
# A[i, j] with i = row and j = column.  This test pins down the order before
# any grid is built from xs[i] (x index, row) and ys[j] (y index, column).
# ---------------------------------------------------------------------------
function make_pattern(rows::Int, cols::Int)
    A = zeros(Int, rows, cols)
    for i in 1:rows
        for j in 1:cols
            A[i, j] = 10 * i + j
        end
    end
    return A
end

function test_pattern()
    A = make_pattern(3, 4)
    @assert A[1, 1] == 11 && A[3, 4] == 34 && A[2, 3] == 23
    @assert A[1, 2] == 12 && A[2, 1] == 21
    println("pattern ok: A[2,3]=", A[2, 3], " A[3,4]=", A[3, 4])
    return A
end

# ---------------------------------------------------------------------------
# Orbit evaluation.  z0 = 0, z_{k+1} = z_k^2 + c.  The derivative with
# respect to c satisfies dz_{k+1} = 2*z_k*dz_k + 1, dz_0 = 0.
# Evaluating through the iteration (rather than through the degree-2048
# polynomial coefficients) keeps every intermediate value bounded for centres.
# ---------------------------------------------------------------------------
function eval_deriv(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    for _ in 1:n
        dz = 2 * z * dz + 1
        z = z * z + c
    end
    return z, dz
end

function eval_F(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for _ in 1:n
        z = z * z + c
    end
    return z
end

# Newton refinement.  Acceptance is judged by the Newton correction
# |f/df|, i.e. the estimated error, not by |f| alone: near c = -2 the
# derivative can be ~1e6, so a correct root can have |f| ~ 1e-9 while
# its error is only ~1e-15.
function newton_refine(c0::ComplexF64, n::Int; maxiter::Int = 80)
    c = c0
    for _ in 1:maxiter
        f, df = eval_deriv(c, n)
        if !isfinite(real(f)) || !isfinite(imag(f)) ||
           !isfinite(real(df)) || !isfinite(imag(df)) || df == 0
            return nothing
        end
        step = f / df
        c -= step
        if abs(step) < 1e-15
            break
        end
        if abs(c) > 3.0
            return nothing
        end
    end
    f, df = eval_deriv(c, n)
    if !isfinite(real(f)) || !isfinite(imag(f)) ||
       !isfinite(real(df)) || !isfinite(imag(df)) || df == 0
        return nothing
    end
    return abs(f / df) < 1e-13 ? c : nothing
end

# One Newton step repeatedly, until the step itself is below 1e-15.
# Used to polish every collected root before filtering.
function polish_root(c0::ComplexF64, n::Int)
    c = c0
    for _ in 1:20
        f, df = eval_deriv(c, n)
        if !isfinite(real(f)) || !isfinite(imag(f)) ||
           !isfinite(real(df)) || !isfinite(imag(df)) || df == 0
            return c0
        end
        step = f / df
        c -= step
        if abs(step) < 1e-15
            break
        end
    end
    return c
end

function polish_all(roots::Vector{ComplexF64}, n::Int)
    out = ComplexF64[]
    for r in roots
        push!(out, polish_root(r, n))
    end
    return dedup(out)
end

# ---------------------------------------------------------------------------
# Complex interval arithmetic for the escape test.  A box (x0,x1,y0,y1)
# is propagated through z -> z^2 + c with rigorous interval bounds.
# If the interval for some iterate is disjoint from the disk |z| <= 2,
# every orbit in the box escapes and the box contains no centre.
# ---------------------------------------------------------------------------
function interval_next(zint, cbox)
    x0, x1, y0, y1 = zint
    cx0, cx1, cy0, cy1 = cbox
    if x0 <= 0 <= x1
        u2lo = 0.0
        u2hi = max(x0 * x0, x1 * x1)
    else
        u2lo = min(x0 * x0, x1 * x1)
        u2hi = max(x0 * x0, x1 * x1)
    end
    if y0 <= 0 <= y1
        v2lo = 0.0
        v2hi = max(y0 * y0, y1 * y1)
    else
        v2lo = min(y0 * y0, y1 * y1)
        v2hi = max(y0 * y0, y1 * y1)
    end
    rlo = u2lo - v2hi + cx0
    rhi = u2hi - v2lo + cx1
    plo = 2 * min(x0 * y0, x0 * y1, x1 * y0, x1 * y1)
    phi = 2 * max(x0 * y0, x0 * y1, x1 * y0, x1 * y1)
    return (rlo, rhi, plo + cy0, phi + cy1)
end

function interval_escape(box, n::Int)
    zint = (0.0, 0.0, 0.0, 0.0)
    for _ in 1:n
        zint = interval_next(zint, box)
        x0, x1, y0, y1 = zint
        dx = (x0 <= 0 <= x1) ? 0.0 : min(abs(x0), abs(x1))
        dy = (y0 <= 0 <= y1) ? 0.0 : min(abs(y0), abs(y1))
        if hypot(dx, dy) > 2.0
            return true
        end
    end
    return false
end

# ---------------------------------------------------------------------------
# Winding number of F(c) = z_n(c) around a rectangle, by adaptive
# subdivision of each edge.  The initial grid is offset so that no grid
# line coincides with the real axis (y = 0) or with x = 0: real centres
# must lie strictly inside a box, not on its boundary.
# ---------------------------------------------------------------------------
function angle_diff(a::ComplexF64, b::ComplexF64)
    d = atan(imag(b), real(b)) - atan(imag(a), real(a))
    while d > pi
        d -= 2 * pi
    end
    while d <= -pi
        d += 2 * pi
    end
    return d
end

function winding_count(box, n::Int)
    x0, x1, y0, y1 = box
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    vals = ComplexF64[]
    for (x, y) in corners
        push!(vals, eval_F(ComplexF64(x, y), n))
    end
    total = Ref(0.0)
    function process(p, q, Fp, Fq, depth::Int)
        d = angle_diff(Fp, Fq)
        if abs(d) < 0.5 || depth >= 14
            total[] += d
            return
        end
        mx = (p[1] + q[1]) / 2
        my = (p[2] + q[2]) / 2
        Fm = eval_F(ComplexF64(mx, my), n)
        process(p, (mx, my), Fp, Fm, depth + 1)
        process((mx, my), q, Fm, Fq, depth + 1)
    end
    for ei in 1:4
        p = corners[ei]
        q = corners[mod1(ei + 1, 4)]
        prev_p = p
        prev_F = vals[ei]
        for k in 1:4
            t = k / 4
            cur = (p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2]))
            cur_F = eval_F(ComplexF64(cur[1], cur[2]), n)
            process(prev_p, cur, prev_F, cur_F, 0)
            prev_p = cur
            prev_F = cur_F
        end
    end
    return Int(round(total[] / (2 * pi)))
end

# Subdivision search: boxes are pruned by interval escape, counted by
# winding, split into four until a box of width <= thr holds exactly one
# root, which is then refined by Newton and required to lie in the box.
function subdivision_search(n::Int; thr::Float64 = 0.001, h::Float64 = 0.02,
                           ox::Float64 = -2.007, oy::Float64 = -1.993)
    nx = 201
    ny = 201
    xs = [ox + (i - 1) * h for i in 1:nx]
    ys = [oy + (j - 1) * h for j in 1:ny]
    @assert xs[1] == ox && ys[1] == oy
    roots = ComplexF64[]
    stack = Tuple{Float64, Float64, Float64, Float64}[]
    # j is the y index (column), i is the x index (row), as in the pattern test.
    for j in 1:ny
        for i in 1:nx
            box = (xs[i], xs[i] + h, ys[j], ys[j] + h)
            if !interval_escape(box, n)
                push!(stack, box)
            end
        end
    end
    println("subdivision initial alive: ", length(stack))
    processed = 0
    while !isempty(stack)
        box = pop!(stack)
        processed += 1
        cnt = winding_count(box, n)
        if cnt == 0
            continue
        end
        w = box[2] - box[1]
        if cnt == 1 && w <= thr + 1e-12
            centre = ComplexF64((box[1] + box[2]) / 2, (box[3] + box[4]) / 2)
            r = newton_refine(centre, n)
            if r !== nothing && box[1] - 1e-9 <= real(r) <= box[2] + 1e-9 &&
               box[3] - 1e-9 <= imag(r) <= box[4] + 1e-9
                push!(roots, r)
                continue
            end
        end
        if w < 1e-7
            continue
        end
        mx = (box[1] + box[2]) / 2
        my = (box[3] + box[4]) / 2
        subs = [(box[1], mx, box[3], my), (mx, box[2], box[3], my),
                (box[1], mx, my, box[4]), (mx, box[2], my, box[4])]
        for s in subs
            if !interval_escape(s, n)
                push!(stack, s)
            end
        end
    end
    println("subdivision processed ", processed, " roots ", length(roots))
    return roots
end

# Deduplication: sort by (real, imag) and merge roots within 1e-9,
# checking a window of recent kept roots (sorting by real alone can
# interleave roots whose imaginary parts are far apart).
function dedup(roots::Vector{ComplexF64})
    sort!(roots, by = x -> (real(x), imag(x)))
    out = ComplexF64[]
    for r in roots
        isdup = false
        lo = max(1, length(out) - 100)
        for k in lo:length(out)
            if abs(r - out[k]) <= 1e-9
                isdup = true
                break
            end
        end
        if !isdup
            push!(out, r)
        end
    end
    return out
end

function merge_roots(list_of_lists::Vector{Vector{ComplexF64}})
    allr = ComplexF64[]
    for lst in list_of_lists
        append!(allr, lst)
    end
    return dedup(allr)
end

# ---------------------------------------------------------------------------
# Real-axis scan: the real polynomial is evaluated on a fine grid and
# every sign change is refined by a bracketed Newton iteration.  This
# reliably finds the real centres clustered near -2 (closest gap
# about 3.6e-6, grid step 1e-6).
# ---------------------------------------------------------------------------
function eval_real_deriv(x::Float64, n::Int)
    z = 0.0
    dz = 0.0
    for _ in 1:n
        dz = 2 * z * dz + 1
        z = z * z + x
    end
    return z, dz
end

function refine_real(a::Float64, b::Float64, fa::Float64, fb::Float64, n::Int)
    x = (a + b) / 2
    for _ in 1:100
        f, df = eval_real_deriv(x, n)
        if (fa > 0) == (f > 0)
            a = x
            fa = f
        else
            b = x
            fb = f
        end
        if abs(b - a) < 1e-14
            return (a + b) / 2
        end
        if df != 0
            xn = x - f / df
            if a < xn < b
                x = xn
            else
                x = (a + b) / 2
            end
        else
            x = (a + b) / 2
        end
    end
    return x
end

function real_scan(n::Int, step::Float64)
    xs = Float64[]
    x = -2.0
    while x <= 0.5 + 1e-12
        push!(xs, x)
        x += step
    end
    roots = Float64[]
    prevx = xs[1]
    prevf = eval_real_deriv(prevx, n)[1]
    for idx in 2:length(xs)
        x = xs[idx]
        f = eval_real_deriv(x, n)[1]
        if prevf == 0.0
            push!(roots, prevx)
        elseif f == 0.0
            push!(roots, x)
        elseif prevf * f < 0
            push!(roots, refine_real(prevx, x, prevf, f, n))
        end
        prevx = x
        prevf = f
    end
    sort!(roots)
    out = Float64[]
    for r in roots
        if isempty(out) || abs(r - out[end]) > 1e-9
            push!(out, r)
        end
    end
    return out
end

# Newton from every point of a grid (xs[i] row, ys[j] column).
function newton_grid(n::Int, step::Float64, xmin::Float64, xmax::Float64,
                    ymin::Float64, ymax::Float64)
    nx = Int(round((xmax - xmin) / step)) + 1
    ny = Int(round((ymax - ymin) / step)) + 1
    xs = [xmin + (i - 1) * step for i in 1:nx]
    ys = [ymin + (j - 1) * step for j in 1:ny]
    roots = ComplexF64[]
    for j in 1:ny
        for i in 1:nx
            r = newton_refine(ComplexF64(xs[i], ys[j]), n)
            if r !== nothing
                push!(roots, r)
            end
        end
    end
    return roots
end

# A root of z_12 has exact period 12 iff none of z_1, ..., z_11 is 0.
# The smallest nonzero |z_k| among period-12 centres is about 0.0015,
# so a threshold of 1e-9 safely separates zero from nonzero.
function is_period_12(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for k in 1:n - 1
        z = z * z + c
        if abs(z) < 1e-9
            return false
        end
    end
    return true
end

function correction_ok(r::ComplexF64, n::Int)
    f, df = eval_deriv(r, n)
    return df != 0 && isfinite(real(f)) && isfinite(imag(f)) &&
           isfinite(real(df)) && isfinite(imag(df)) && abs(f / df) < 1e-12
end

function main()
    test_pattern()
    n = 12
    sub = subdivision_search(n; thr = 0.001)
    realr = real_scan(n, 1e-6)
    grid1 = newton_grid(n, 0.005, -2.0, 0.5, -1.5, 1.5)
    grid2 = newton_grid(n, 0.0025, -2.0, 0.5, -1.5, 1.5)
    all = merge_roots([sub, ComplexF64.(realr), grid1, grid2])
    all = polish_all(all, n)
    println("collected distinct roots: ", length(all), " (expected 2048)")

    # Fallback searches, only if the expected 2048 roots were not found.
    attempts = 0
    while length(all) < 2048 && attempts < 3
        attempts += 1
        if attempts == 1
            extra = newton_grid(n, 0.00125, -2.0, 0.5, -1.5, 1.5)
        elseif attempts == 2
            extra = subdivision_search(n; thr = 0.0005, ox = -2.003, oy = -1.997)
        else
            extra = newton_grid(n, 0.0025, -1.9987, 0.4987, -1.4987, 1.4987)
        end
        all = polish_all(merge_roots([all, extra]), n)
        println("after fallback ", attempts, ": ", length(all))
    end

    if length(all) > 2048
        kept = ComplexF64[]
        for r in all
            if correction_ok(r, n)
                push!(kept, r)
            end
        end
        all = dedup(kept)
        println("after correction filter: ", length(all))
    end

    prim = ComplexF64[]
    for r in all
        if is_period_12(r, n)
            push!(prim, r)
        end
    end
    # Snap roots on the real axis to exactly zero imaginary part.
    snapped = ComplexF64[]
    for r in prim
        if abs(imag(r)) < 1e-12
            push!(snapped, ComplexF64(real(r), 0.0))
        else
            push!(snapped, r)
        end
    end
    sort!(snapped, by = x -> (real(x), imag(x)))
    realcount = 0
    for r in snapped
        if imag(r) == 0.0
            realcount += 1
        end
    end
    println("period-12 centres: ", length(snapped), " real: ", realcount)

    open("centres.csv", "w") do io
        println(io, "x,y")
        for r in snapped
            @printf(io, "%.17f,%.17f\n", real(r), imag(r))
        end
    end
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n", length(snapped), realcount)
    end
    return snapped
end

main()
