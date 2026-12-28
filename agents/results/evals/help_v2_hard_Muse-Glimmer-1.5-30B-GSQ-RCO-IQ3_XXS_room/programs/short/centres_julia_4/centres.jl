using Printf

# Column-major order check on a 3 x 4 pattern.
# Julia fills arrays column by column: A[1,1], A[2,1], A[3,1], A[1,2], ...
function check_column_major()
    A = reshape(collect(1:12), 3, 4)
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[2, 4] == 11 && A[3, 4] == 12
    return true
end

# Gauss-Legendre nodes and weights on [-1, 1], by Newton iteration
# on the Legendre polynomial (standard algorithm).
function gauss_legendre(m::Int)
    xs = Vector{Float64}(undef, m)
    ws = Vector{Float64}(undef, m)
    for i in 1:(m ÷ 2)
        x = cos(pi * (i - 0.25) / (m + 0.5))
        for _ in 1:100
            # Legendre polynomial P_m(x) and its derivative, by recurrence.
            p0 = 1.0
            p1 = x
            for k in 2:m
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            end
            # p1 = P_m(x); derivative from recurrence relation.
            dp = m * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-15
                break
            end
        end
        # recompute P_m and derivative at the converged root
        p0 = 1.0
        p1 = x
        for k in 2:m
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        end
        dp = m * (x * p1 - p0) / (x * x - 1.0)
        xs[i] = -x
        xs[m + 1 - i] = x
        ws[i] = 2.0 / ((1.0 - x * x) * dp * dp)
        ws[m + 1 - i] = ws[i]
    end
    return xs, ws
end

# z_n and dz_n/dc for z_0 = 0, z_n = z_{n-1}^2 + c.
function eval_p(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    for _ in 1:n
        dz = 2.0 * z * dz + 1.0
        z = z * z + c
    end
    return z, dz
end

# p'(c)/p(c) for p(c) = z_12(c), computed with power-of-two scaling
# so that orbits outside the Mandelbrot set do not overflow.
function logderiv(c::ComplexF64)
    zs = 0.0 + 0.0im
    dzs = 0.0 + 0.0im
    e = 0
    for _ in 1:12
        e2 = 2 * e
        add = e2 < 200 ? c * (2.0^(-e2)) : 0.0 + 0.0im
        adddz = e2 < 200 ? 2.0^(-e2) : 0.0
        zs_new = zs * zs + add
        dzs_new = 2.0 * zs * dzs + adddz
        if abs(zs_new) > 1024.0
            s = Int(floor(log(abs(zs_new)) / log(2.0)))
            zs_new /= 2.0^s
            dzs_new /= 2.0^s
            e2 += s
        end
        zs = zs_new
        dzs = dzs_new
        e = e2
    end
    return dzs / zs
end

# Number of roots of z_12 inside the rectangle, by the argument
# principle: (1/(2*pi*i)) * integral of p'/p along the boundary.
# Returns (count, ok); ok is false if no quadrature level gives a
# value within 0.01 of an integer.
function count_rect(x0::Float64, x1::Float64, y0::Float64, y1::Float64, tables)
    for m in (32, 64, 128, 256)
        nodes, weights = tables[m]
        total = 0.0 + 0.0im
        # bottom edge, left to right
        for j in 1:m
            total += weights[j] * logderiv(x0 + ((x1 - x0) / 2) * (nodes[j] + 1) + 1.0im * y0) * ((x1 - x0) / 2)
        end
        # right edge, bottom to top
        for j in 1:m
            total += weights[j] * logderiv(x1 + 1.0im * (y0 + ((y1 - y0) / 2) * (nodes[j] + 1))) * (1.0im * (y1 - y0) / 2)
        end
        # top edge, right to left
        for j in 1:m
            total += weights[j] * logderiv(x1 - ((x1 - x0) / 2) * (nodes[j] + 1) + 1.0im * y1) * (-(x1 - x0) / 2)
        end
        # left edge, top to bottom
        for j in 1:m
            total += weights[j] * logderiv(x0 + 1.0im * (y1 - ((y1 - y0) / 2) * (nodes[j] + 1))) * (-1.0im * (y1 - y0) / 2)
        end
        cnt = total / (2.0im * pi)
        r = round(cnt.re)
        if abs(cnt.re - r) < 0.01 && abs(cnt.im) < 0.01
            return Int(r), true
        end
    end
    return 0, false
end

# Newton iteration for z_12(c) = 0. Stops when the step is < 1e-14
# (the residual can stay at ~1e-12 for roots with a large derivative).
function newton(c::ComplexF64)
    for _ in 1:40
        z, dz = eval_p(c, 12)
        if dz == 0 || !isfinite(z)
            return nothing
        end
        step = z / dz
        c -= step
        if abs(step) < 1e-14
            return c
        end
    end
    z, _ = eval_p(c, 12)
    return (isfinite(z) && abs(z) < 1e-8) ? c : nothing
end

function split_box(box)
    x0, x1, y0, y1 = box
    xm = x0 + 0.5 * (x1 - x0) + 0.001 * (x1 - x0)
    ym = y0 + 0.5 * (y1 - y0) + 0.001 * (y1 - y0)
    return [(x0, xm, y0, ym), (xm, x1, y0, ym),
            (x0, xm, ym, y1), (xm, x1, ym, y1)]
end

# Find every root of z_12, by recursive subdivision.
function find_all_roots(tables)
    roots = ComplexF64[]
    stack = [(-2.5, 2.5, -2.5, 2.5)]
    while !isempty(stack)
        box = pop!(stack)
        x0, x1, y0, y1 = box
        cnt, ok = count_rect(x0, x1, y0, y1, tables)
        if !ok || cnt > 1
            if x1 - x0 < 2e-6
                error("tiny box with uncertain or multiple roots: $box")
            end
            for sub in split_box(box)
                push!(stack, sub)
            end
            continue
        end
        if cnt == 0
            continue
        end
        found = nothing
        fracs = (0.5, 0.25, 0.75, 0.15, 0.85, 0.1, 0.9, 0.3, 0.7)
        for fx in fracs
            for fy in fracs
                r = newton(x0 + fx * (x1 - x0) + 1.0im * (y0 + fy * (y1 - y0)))
                if r !== nothing && x0 - 1e-9 <= r.re <= x1 + 1e-9 &&
                   y0 - 1e-9 <= r.im <= y1 + 1e-9 &&
                   !any(abs(r - a) < 1e-8 for a in roots)
                    found = r
                    break
                end
            end
            if found !== nothing
                break
            end
        end
        if found === nothing
            if x1 - x0 < 2e-6
                error("tiny box with no Newton root: $box")
            end
            for sub in split_box(box)
                push!(stack, sub)
            end
        else
            push!(roots, found)
        end
    end
    return roots
end

# Refine a root that lies on the real axis using real Newton iteration.
function refine_real(x::Float64)
    for _ in 1:40
        z = 0.0
        dz = 0.0
        for _ in 1:12
            dz = 2.0 * z * dz + 1.0
            z = z * z + x
        end
        step = z / dz
        x -= step
        if abs(step) < 1e-15
            break
        end
    end
    return x
end

# True if z_k != 0 for all 1 <= k <= 11 (primitive period 12).
function is_primitive(c::ComplexF64)
    z = 0.0 + 0.0im
    for k in 1:11
        z = z * z + c
        if abs(z) < 1e-9
            return false
        end
    end
    return true
end

function main()
    check_column_major()
    tables = Dict{Int, Tuple{Vector{Float64}, Vector{Float64}}}()
    for m in (32, 64, 128, 256)
        tables[m] = gauss_legendre(m)
    end
    roots = find_all_roots(tables)
    @assert length(roots) == 2048
    centres = ComplexF64[]
    nreal = 0
    for c in roots
        if !is_primitive(c)
            continue
        end
        if abs(c.im) < 1e-9
            x = refine_real(c.re)
            z, _ = eval_p(x + 0.0im, 12)
            @assert abs(z) < 1e-7
            push!(centres, x + 0.0im)
            nreal += 1
        else
            push!(centres, c)
        end
    end
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            y = c.im == 0.0 ? 0.0 : c.im
            # print with at least 15 decimal places; a real root has y exactly 0
            println(io, @sprintf("%.15f,%.15f", c.re, y))
        end
    end
    open("results.json", "w") do io
        println(io, "{\"centres\": $(length(centres)), \"real\": $nreal}")
    end
    println("found $(length(roots)) roots of z12, $(length(centres)) primitive centres, $nreal real")
end

main()
