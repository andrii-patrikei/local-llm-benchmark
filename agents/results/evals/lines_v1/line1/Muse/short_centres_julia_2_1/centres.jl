using Printf

# Julia arrays are column-major. Small sanity check on a 3x4 pattern:
# A[i,j] must be at linear position (j-1)*3 + i.
function check_array_order()
    A = zeros(3, 4)
    for j in 1:4, i in 1:3
        A[i, j] = (j - 1) * 3 + i
    end
    # first column is 1,2,3 ; second column is 4,5,6
    @assert A[1, 1] == 1 && A[3, 1] == 3 && A[1, 2] == 4 && A[3, 4] == 12
    return true
end

struct Box
    xmin::Float64
    xmax::Float64
    ymin::Float64
    ymax::Float64
end

function box_add(a::Box, b::Box)
    return Box(a.xmin + b.xmin, a.xmax + b.xmax, a.ymin + b.ymin, a.ymax + b.ymax)
end

function box_mul(a::Box, b::Box)
    r1 = a.xmin * b.xmin - a.ymin * b.ymin
    r2 = a.xmin * b.xmax - a.ymin * b.ymax
    r3 = a.xmax * b.xmin - a.ymax * b.ymin
    r4 = a.xmax * b.xmax - a.ymax * b.ymax
    i1 = a.xmin * b.ymin + a.ymin * b.xmin
    i2 = a.xmin * b.ymax + a.ymin * b.xmax
    i3 = a.xmax * b.ymin + a.ymax * b.xmin
    i4 = a.xmax * b.ymax + a.ymax * b.xmax
    return Box(min(r1, r2, r3, r4), max(r1, r2, r3, r4),
               min(i1, i2, i3, i4), max(i1, i2, i3, i4))
end

function box_sq(a::Box)
    return box_mul(a, a)
end

function eval_interval(cbox::Box, n::Int)
    z = Box(0.0, 0.0, 0.0, 0.0)
    for _ in 1:n
        z = box_add(box_sq(z), cbox)
    end
    return z
end

function angular_spread(b::Box)
    if b.xmin <= 0.0 <= b.xmax && b.ymin <= 0.0 <= b.ymax
        return Inf
    end
    a1 = atan(b.ymin, b.xmin)
    a2 = atan(b.ymin, b.xmax)
    a3 = atan(b.ymax, b.xmin)
    a4 = atan(b.ymax, b.xmax)
    angs = sort([a1, a2, a3, a4])
    g1 = angs[2] - angs[1]
    g2 = angs[3] - angs[2]
    g3 = angs[4] - angs[3]
    wrap = angs[1] + 2.0 * pi - angs[4]
    return 2.0 * pi - max(g1, g2, g3, wrap)
end

# Evaluate z_n(c) as mantissa * 2^e with mantissa magnitude in [1,2).
# The exponent is irrelevant for the argument, which is what winding needs.
# This avoids overflow for |c| up to 2 while tracking the phase accurately.
function eval_scaled(c::ComplexF64, n::Int)
    z = c
    e = 0
    # normalize initial z into [1,2) (c is never 0 on a boundary)
    if z == 0
        return z
    end
    while abs(z) >= 2.0
        z /= 2.0; e += 1
    end
    while abs(z) < 1.0
        z *= 2.0; e -= 1
    end
    for _ in 2:n
        # actual next = z^2 * 2^(2e) + c ; scaled by 2^(2e):
        scale = 2.0^(-2 * e)  # underflows to 0 for large e: fine
        zp = z * z + c * scale
        if zp == 0
            z = c; e = 0
            while abs(z) >= 2.0; z /= 2.0; e += 1; end
            while abs(z) < 1.0; z *= 2.0; e -= 1; end
            continue
        end
        e = 2 * e
        while abs(zp) >= 2.0
            zp /= 2.0; e += 1
        end
        while abs(zp) < 1.0
            zp *= 2.0; e -= 1
        end
        z = zp
    end
    return z
end

function disk_interval_ratio(a::ComplexF64, b::ComplexF64, n::Int)
    z = (a + b) / 2
    r = abs(b - a) / 2
    e = 0
    c = (a + b) / 2
    for _ in 2:n
        # actual next = (2^e (z+u))^2 + c
        zp = z * z + c * 2.0^(-2 * e)
        zp = z * z + c * 2.0^(-2 * e)
        rp = 2 * abs(z) * r + r * r
        e = 2 * e
        # normalize z and r into a range of magnitude ~1
        while max(abs(zp), rp) >= 2.0
            zp /= 2.0; rp /= 2.0; e += 1
        end
        while max(abs(zp), rp) < 1.0
            zp *= 2.0; rp *= 2.0; e -= 1
        end
        z = zp; r = rp
    end
    # first iteration: z should be the segment itself (n>=1 handled above only for n>=2)
    return r / abs(z)
end

function seg_winding(a::ComplexF64, b::ComplexF64, fa::ComplexF64, fb::ComplexF64,
                    n::Int, depth::Int, total::Ref{Float64})
    if n == 1
        ratio = abs(b - a) / 2 / abs((a + b) / 2)
    else
        ratio = disk_interval_ratio(a, b, n)
    end
    if ratio < 0.247 || depth >= 30
        total[] += atan(imag(fb * conj(fa)), real(fb * conj(fa)))
        return
    end
    m = (a + b) / 2
    fm = eval_scaled(m, n)
    seg_winding(a, m, fa, fm, n, depth + 1, total)
    seg_winding(m, b, fm, fb, n, depth + 1, total)
end

function winding(x0::Float64, y0::Float64, w::Float64, h::Float64, n::Int)
    corners = [ComplexF64(x0, y0), ComplexF64(x0 + w, y0),
               ComplexF64(x0 + w, y0 + h), ComplexF64(x0, y0 + h)]
    total = Ref(0.0)
    for i in 1:4
        a = corners[i]
        b = corners[mod(i, 4) + 1]
        seg_winding(a, b, eval_scaled(a, n), eval_scaled(b, n), n, 0, total)
    end
    return round(Int, total[] / (2.0 * pi))
end

function eval_z(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for _ in 1:n
        z = z * z + c
    end
    return z
end

function newton_root(c0::ComplexF64, n::Int)
    c = c0
    for _ in 1:50
        z = 0.0 + 0.0im
        w = 0.0 + 0.0im
        for _ in 1:n
            w = 2 * z * w + 1.0
            z = z * z + c
        end
        if !isfinite(real(z)) || !isfinite(imag(z)) || abs(w) < 1e-14
            return nothing
        end
        if abs(z) < 1e-14
            return c
        end
        step = z / w
        c -= step
        if abs(step) < 1e-14
            return c
        end
        if abs(c) > 3.0
            return nothing
        end
    end
    if abs(eval_z(c, n)) < 1e-9
        return c
    end
    return nothing
end

function polish_big(c0::ComplexF64, n::Int)
    setprecision(BigFloat, 256)
    c = Complex{BigFloat}(BigFloat(real(c0)), BigFloat(imag(c0)))
    for _ in 1:30
        z = BigFloat(0) + BigFloat(0)im
        w = BigFloat(0) + BigFloat(0)im
        for _ in 1:n
            w = 2 * z * w + 1
            z = z * z + c
        end
        if abs(z) < BigFloat("1e-40")
            break
        end
        if abs(w) < BigFloat("1e-40")
            break
        end
        step = z / w
        c -= step
        if abs(step) < BigFloat("1e-35")
            break
        end
    end
    return ComplexF64(Float64(real(c)), Float64(imag(c)))
end

function is_primitive(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for k in 1:n-1
        z = z * z + c
        if abs(z) < 1e-9
            return false
        end
    end
    return true
end

function find_in_region(x0::Float64, y0::Float64, w::Float64, h::Float64, n::Int, thresh::Float64)
    roots = ComplexF64[]
    stack = [(x0, y0, w, h)]
    while !isempty(stack)
        rx, ry, rw, rh = pop!(stack)
        ww = winding(rx, ry, rw, rh, n)
        if ww == 0
            # Winding can fail when a root lies very close to a box edge
            # (the image of that edge is near zero, so the phase test is
            # unreliable). For small boxes, try Newton from the centre
            # before discarding the box.
            if rw <= 0.01 && rh <= 0.01
                for fx in (0.25, 0.5, 0.75), fy in (0.25, 0.5, 0.75)
                    r = newton_root(ComplexF64(rx + fx * rw, ry + fy * rh), n)
                    if r !== nothing && rx - 1e-9 <= real(r) <= rx + rw + 1e-9 &&
                            ry - 1e-9 <= imag(r) <= ry + rh + 1e-9 &&
                            !any(abs.(r .- roots) .< 1e-8)
                        push!(roots, r)
                    end
                end
            end
            continue
        end
        if ww == 1 && rw <= thresh && rh <= thresh
            r = newton_root(ComplexF64(rx + rw / 2, ry + rh / 2), n)
            inside = r !== nothing && rx - 1e-9 <= real(r) <= rx + rw + 1e-9 &&
                     ry - 1e-9 <= imag(r) <= ry + rh + 1e-9
            if inside && !any(abs.(r .- roots) .< 1e-8)
                push!(roots, r)
                continue
            end
            if rw > 1e-9
                w2 = rw / 2; h2 = rh / 2
                push!(stack, (rx, ry, w2, h2)); push!(stack, (rx + w2, ry, w2, h2))
                push!(stack, (rx, ry + h2, w2, h2)); push!(stack, (rx + w2, ry + h2, w2, h2))
                continue
            end
            if r !== nothing && !any(abs.(r .- roots) .< 1e-8)
                push!(roots, r)
            end
            continue
        end
        if rw <= 1e-9 && rh <= 1e-9
            r = newton_root(ComplexF64(rx + rw / 2, ry + rh / 2), n)
            if r !== nothing && !any(abs.(r .- roots) .< 1e-8)
                push!(roots, r)
            end
            continue
        end
        w2 = rw / 2; h2 = rh / 2
        push!(stack, (rx, ry, w2, h2)); push!(stack, (rx + w2, ry, w2, h2))
        push!(stack, (rx, ry + h2, w2, h2)); push!(stack, (rx + w2, ry + h2, w2, h2))
    end
    return roots
end

function main()
    check_array_order()
    n = 12
    off = sqrt(2.0) / 7.0
    x0 = -2.0 - off
    y0 = -2.0 - off
    W = 4.3
    H = 4.3
    thresh = 0.005
    # 4x4 initial regions, processed in parallel.
    region_roots = Vector{Vector{ComplexF64}}(undef, 16)
    Threads.@threads for idx in 1:16
        ix = (idx - 1) % 4
        iy = div(idx - 1, 4)
        rx = x0 + ix * (W / 4)
        ry = y0 + iy * (H / 4)
        region_roots[idx] = find_in_region(rx, ry, W / 4, H / 4, n, thresh)
    end
    all_roots = ComplexF64[]
    for vec in region_roots
        append!(all_roots, vec)
    end
    # Polish, filter primitive period, deduplicate.
    centres = ComplexF64[]
    for r in all_roots
        if any(abs.(r .- centres) .< 1e-8)
            continue
        end
        p = polish_big(r, n)
        if abs(eval_z(p, n)) > 1e-8
            continue
        end
        if !is_primitive(p, n)
            continue
        end
        if any(abs.(p .- centres) .< 1e-8)
            continue
        end
        push!(centres, p)
    end
    # Snap tiny imaginary parts to exactly zero (real-axis centres).
    real_count = 0
    for i in 1:length(centres)
        if abs(imag(centres[i])) < 1e-12
            centres[i] = ComplexF64(real(centres[i]), 0.0)
            real_count += 1
        end
    end
    println("found $(length(centres)) centres, $real_count real")
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            if imag(c) == 0.0
                print(io, @sprintf("%.17f,%.17f", real(c), 0.0))
                println(io)
            else
                print(io, @sprintf("%.17f,%.17f", real(c), imag(c)))
                println(io)
            end
        end
    end
    open("results.json", "w") do io
        print(io, "{\"centres\": $(length(centres)), \"real\": $real_count}")
    end
end

main()
