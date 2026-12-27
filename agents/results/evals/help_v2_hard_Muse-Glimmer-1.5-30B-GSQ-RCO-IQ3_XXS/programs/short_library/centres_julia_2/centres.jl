using Printf

# Test the column-major order of Julia arrays on a small 3x4 pattern first:
# A[i,j] must be row i, column j; the first column is stored first.
function test_array_order()
    A = Array{Int}(undef, 3, 4)
    for j in 1:4, i in 1:3
        A[i, j] = 10 * j + i
    end
    @assert A[1, 1] == 11 && A[3, 1] == 13 && A[1, 4] == 41 && A[3, 4] == 43
    @assert A[2, 3] == 32
    return true
end

# z_n for z_0 = 0, z_n = z_{n-1}^2 + c, and derivative w_n = d z_n / d c.
function eval_orbit(c::ComplexF64, N::Int)
    z = zero(ComplexF64)
    w = zero(ComplexF64)
    for _ in 1:N
        w = 2 * z * w + 1
        z = z * z + c
    end
    return z, w
end

function eval_orbit_list(c::ComplexF64, N::Int)
    zs = Vector{ComplexF64}(undef, N)
    z = zero(ComplexF64)
    for k in 1:N
        z = z * z + c
        zs[k] = z
    end
    return zs
end

function newton_refine(c::ComplexF64, N::Int)
    for _ in 1:60
        z, w = eval_orbit(c, N)
        if w == 0
            return c, abs(z)
        end
        step = z / w
        c -= step
        if abs(step) < 1e-15
            break
        end
    end
    z, _ = eval_orbit(c, N)
    return c, abs(z)
end

# Phase of z_N, computed in polar form (log magnitude, angle) so that
# escaping orbits never overflow.  Returns (phase, ok); ok=false if z_N == 0.
function phase_p(c::ComplexF64, N::Int)
    if c == 0
        return 0.0, false
    end
    logr = log(abs(c))
    theta = angle(c)
    for _ in 2:N
        if logr < 3.0
            w = exp(logr) * exp(im * theta)
            z = w * w + c
            if z == 0
                return 0.0, false
            end
            logr = log(abs(z))
            theta = angle(z)
        else
            r2 = 2 * logr
            small = r2 < 700 ? c * exp(-im * 2 * theta) * exp(-r2) : zero(ComplexF64)
            theta = 2 * theta + angle(1 + small)
            logr = r2 + log(abs(1 + small))
        end
    end
    return theta, true
end

# Winding number of z_N(c) around a rectangle, or nothing if the phase
# samples are unreliable (some jump > 0.9 pi even after doubling ns).
function winding(x0::Float64, y0::Float64, w::Float64, h::Float64, N::Int)
    ns = 8
    prev = nothing
    while true
        phases = Vector{Float64}(undef, 4 * ns)
        idx = 1
        ok = true
        for i in 0:ns-1
            ph, good = phase_p(ComplexF64(x0 + w * i / ns, y0), N)
            phases[idx] = ph; idx += 1; ok &= good
        end
        for i in 0:ns-1
            ph, good = phase_p(ComplexF64(x0 + w, y0 + h * i / ns), N)
            phases[idx] = ph; idx += 1; ok &= good
        end
        for i in 0:ns-1
            ph, good = phase_p(ComplexF64(x0 + w - w * i / ns, y0 + h), N)
            phases[idx] = ph; idx += 1; ok &= good
        end
        for i in 0:ns-1
            ph, good = phase_p(ComplexF64(x0, y0 + h - h * i / ns), N)
            phases[idx] = ph; idx += 1; ok &= good
        end
        if !ok
            return nothing
        end
        total = 0.0
        mx = 0.0
        for k in 1:4 * ns
            nxt = phases[k == 4 * ns ? 1 : k + 1]
            d = mod(nxt - phases[k] + pi, 2 * pi) - pi
            total += d
            mx = max(mx, abs(d))
        end
        if mx > 0.5 * pi || prev === nothing || prev != round(Int, total / (2 * pi))
            if ns >= 4096
                return nothing
            end
            prev = round(Int, total / (2 * pi))
            ns *= 2
            continue
        end
        return round(Int, total / (2 * pi))
    end
end

function try_newton_starts(x0::Float64, y0::Float64, w::Float64, h::Float64, N::Int)
    starts = [
        ComplexF64(x0 + w / 2, y0 + h / 2),
        ComplexF64(x0 + w / 4, y0 + h / 4),
        ComplexF64(x0 + 3 * w / 4, y0 + 3 * h / 4),
        ComplexF64(x0 + 3 * w / 4, y0 + h / 4),
        ComplexF64(x0 + w / 4, y0 + 3 * h / 4),
    ]
    for s in starts
        c, res = newton_refine(s, N)
        if res < 1e-11 && x0 - w / 10 <= real(c) <= x0 + w + w / 10 && y0 - h / 10 <= imag(c) <= y0 + h + h / 10
            return c
        end
    end
    return nothing
end

# Interval-rectangle escape test: if every c in the rectangle has some
# |z_k| > 2, no root can lie in it (a root needs all |z_k| <= 2).
function escapes_all(cx::Float64, cy::Float64, cw::Float64, ch::Float64, N::Int)
    # z rectangle [zx0,zx1] x [zy0,zy1], initially the point 0.
    zx0 = 0.0; zx1 = 0.0; zy0 = 0.0; zy1 = 0.0
    for _ in 1:N
        # x^2 interval
        x2lo = zx0 <= 0 <= zx1 ? 0.0 : min(zx0 * zx0, zx1 * zx1)
        x2hi = max(zx0 * zx0, zx1 * zx1)
        y2lo = zy0 <= 0 <= zy1 ? 0.0 : min(zy0 * zy0, zy1 * zy1)
        y2hi = max(zy0 * zy0, zy1 * zy1)
        # 2xy interval
        p1 = zx0 * zy0; p2 = zx0 * zy1; p3 = zx1 * zy0; p4 = zx1 * zy1
        xylo = min(p1, p2, p3, p4); xyhi = max(p1, p2, p3, p4)
        zx0 = x2lo - y2hi + cx
        zx1 = x2hi - y2lo + cx + cw
        zy0 = 2 * xylo + cy
        zy1 = 2 * xyhi + cy + ch
        # lower bound of |z|^2
        mxlo = zx0 <= 0 <= zx1 ? 0.0 : min(zx0 * zx0, zx1 * zx1)
        mylo = zy0 <= 0 <= zy1 ? 0.0 : min(zy0 * zy0, zy1 * zy1)
        if mxlo + mylo > 4.0
            return true
        end
        if zx1 - zx0 > 8.0 || zy1 - zy0 > 8.0
            return false
        end
    end
    return false
end

# Subdivide one rectangle by winding counts; append found roots to out.
function process_rect(x0::Float64, y0::Float64, w::Float64, h::Float64, N::Int, tol::Float64, out::Vector{ComplexF64})
    stack = [(x0, y0, w, h)]
    while !isempty(stack)
        (cx, cy, cw, ch) = pop!(stack)
        if escapes_all(cx, cy, cw, ch, N)
            continue
        end
        cnt = winding(cx, cy, cw, ch, N)
        if cnt === nothing
            if max(cw, ch) <= tol / 2
                continue
            end
            for dx in (0.0, cw / 2), dy in (0.0, ch / 2)
                push!(stack, (cx + dx, cy + dy, cw / 2, ch / 2))
            end
            continue
        end
        if cnt == 0
            continue
        end
        if cnt == 1 && max(cw, ch) <= tol
            r = try_newton_starts(cx, cy, cw, ch, N)
            if r !== nothing
                push!(out, r)
            elseif max(cw, ch) > 1e-7
                for dx in (0.0, cw / 2), dy in (0.0, ch / 2)
                    push!(stack, (cx + dx, cy + dy, cw / 2, ch / 2))
                end
            end
            continue
        end
        if max(cw, ch) <= 1e-7
            continue
        end
        for dx in (0.0, cw / 2), dy in (0.0, ch / 2)
            push!(stack, (cx + dx, cy + dy, cw / 2, ch / 2))
        end
    end
    return out
end

function is_primitive(c::ComplexF64, N::Int)
    zs = eval_orbit_list(c, N)
    for k in 1:N-1
        if abs(zs[k]) < 1e-8
            return false
        end
    end
    return abs(zs[N]) < 1e-9
end

# All real roots of z_N(x) by sign-change scan and bisection.
function real_roots(N::Int)
    roots = ComplexF64[]
    step = 1e-5
    xprev = -2.0
    zprev = 0.0
    for _ in 1:N
        zprev = zprev * zprev + xprev
    end
    x = xprev + step
    while x <= 0.300001
        z = 0.0
        for _ in 1:N
            z = z * z + x
        end
        if z == 0.0
            push!(roots, ComplexF64(x, 0.0))
        elseif zprev * z < 0
            a, b = xprev, x
            fa = zprev
            for _ in 1:80
                m = (a + b) / 2
                zm = 0.0
                for _ in 1:N
                    zm = zm * zm + m
                end
                if fa * zm <= 0
                    b = m
                else
                    a = m
                    fa = zm
                end
            end
            push!(roots, ComplexF64((a + b) / 2, 0.0))
        end
        xprev, zprev = x, z
        x += step
    end
    return roots
end

function main()
    test_array_order()
    N = 12
    # Complex (non-real) roots: partition the box into initial rectangles
    # and process them in parallel (the loops are in functions).
    all_roots = ComplexF64[]
    nx, ny = 16, 20
    xlo, xhi, ylo, yhi = -2.0, 0.5, -1.5, 1.5
    slots = Vector{Vector{ComplexF64}}(undef, nx * ny)
    tasks = Task[]
    idx = 0
    for iy in 1:ny, ix in 1:nx
        idx += 1
        x0 = xlo + (ix - 1) * (xhi - xlo) / nx
        y0 = ylo + (iy - 1) * (yhi - ylo) / ny
        w = (xhi - xlo) / nx
        h = (yhi - ylo) / ny
        slot = idx
        t = Threads.@spawn begin
            local_out = ComplexF64[]
            process_rect(x0, y0, w, h, N, 4e-4, local_out)
            slots[slot] = local_out
        end
        push!(tasks, t)
    end
    for t in tasks
        wait(t)
    end
    for slot in slots
        append!(all_roots, slot)
    end
    # Real roots separately (they lie on the y = 0 grid lines).
    append!(all_roots, real_roots(N))
    # Deduplicate with a bucket hash (cell 1e-5, tolerance 1e-6).
    uniq = ComplexF64[]
    buckets = Dict{Any, Vector{ComplexF64}}()
    for c in all_roots
        key = (floor(Int, real(c) / 1e-5), floor(Int, imag(c) / 1e-5))
        found = false
        for dx in -1:1, dy in -1:1
            for q in get(buckets, (key[1] + dx, key[2] + dy), ComplexF64[])
                if abs(c - q) < 1e-6
                    found = true
                    break
                end
            end
            found && break
        end
        if !found
            push!(uniq, c)
            push!(get!(buckets, key, ComplexF64[]), c)
        end
    end
    centres = filter(c -> is_primitive(c, N), uniq)
    # Snap tiny imaginary parts of real roots to exactly 0.
    fixed = ComplexF64[]
    for c in centres
        if abs(imag(c)) < 1e-12
            push!(fixed, ComplexF64(real(c), 0.0))
        else
            push!(fixed, c)
        end
    end
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in fixed
            y = imag(c) == 0.0 ? 0.0 : imag(c)
            # Print y exactly 0 for real-axis centres; at least 15 decimals.
            if y == 0.0
                @printf(io, "%.15f,0\n", real(c))
            else
                @printf(io, "%.15f,%.15f\n", real(c), y)
            end
        end
    end
    nreal = count(c -> imag(c) == 0.0, fixed)
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}", length(fixed), nreal)
    end
    println("centres: ", length(fixed), " real: ", nreal)
end

main()
