using Printf

const NPERIOD = 12

# f(c) = z_N with z_0 = 0, z_{n+1} = z_n^2 + c; also derivative wrt c.
function orbit_f_der(c::ComplexF64)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    for _ in 1:NPERIOD
        dz = 2.0 * z * dz + 1.0
        z = z * z + c
    end
    return z, dz
end

function orbit_values(c::ComplexF64)
    vals = Vector{ComplexF64}(undef, NPERIOD)
    z = 0.0 + 0.0im
    for i in 1:NPERIOD
        z = z * z + c
        vals[i] = z
    end
    return vals
end

# Phase of z_N, computed with magnitude capped to keep it finite.
# When |z| is capped, the phase of z^2 + c is still accurate because
# c is negligible compared with z^2.
function phase_of_f(c::ComplexF64)
    z = 0.0 + 0.0im
    for _ in 1:NPERIOD
        z = z * z + c
        az = abs(z)
        if az > 50.0
            z *= 50.0 / az
        end
    end
    return atan(z.im, z.re)
end

# Stable computation of f'(c)/f(c) = r_N.
# r_1 = 1/c, and r_{n+1} = (2 r_n + 1/z_n^2) / (1 + c/z_n^2),
# which avoids overflow when z_n is large.
function ratio_f_der(c::ComplexF64)
    if c == 0.0
        return Inf
    end
    r = 1.0 / c
    z = c
    large = false
    for _ in 2:NPERIOD
        if large
            r = 2.0 * r
        else
            if z == 0.0
                return Inf
            end
            inv = 1.0 / (z * z)
            den = 1.0 + c * inv
            if den == 0.0
                return Inf
            end
            r = (2.0 * r + inv) / den
            z = z * z + c
            if abs(z) > 20.0
                large = true
            end
        end
    end
    return r
end

function phase_and_ratio(c::ComplexF64)
    return phase_of_f(c), ratio_f_der(c)
end

function angle_diff(a::Float64, b::Float64)
    d = b - a
    while d > pi
        d -= 2.0 * pi
    end
    while d <= -pi
        d += 2.0 * pi
    end
    return d
end

# Winding number contribution of segment a -> b, adaptively subdivided
# until |r| * length <= 0.5 at the sampled points (endpoints and midpoint).
# Then the true phase change along the segment is < pi, so the principal
# phase difference is the true change.
function edge_winding(a::ComplexF64, b::ComplexF64)
    total = 0.0
    stack = Tuple{ComplexF64,ComplexF64,Int}[(a, b, 0)]
    while !isempty(stack)
        (sa, sb, depth) = pop!(stack)
        pa, ra = phase_and_ratio(sa)
        pb, rb = phase_and_ratio(sb)
        pm, rm = phase_and_ratio((sa + sb) / 2.0)
        maxr = max(abs(ra), abs(rb), abs(rm))
        if depth > 50 || maxr * abs(sb - sa) <= 0.5
            total += angle_diff(pa, pb)
        else
            m = (sa + sb) / 2.0
            push!(stack, (sa, m, depth + 1))
            push!(stack, (m, sb, depth + 1))
        end
    end
    return total
end

function winding_rect(xlo::Float64, xhi::Float64, ylo::Float64, yhi::Float64)
    pts = ComplexF64[complex(xlo, ylo), complex(xhi, ylo), complex(xhi, yhi), complex(xlo, yhi)]
    tot = 0.0
    for i in 1:4
        tot += edge_winding(pts[i], pts[i == 4 ? 1 : i + 1])
    end
    return round(Int, tot / (2.0 * pi))
end

function split_rect(xlo::Float64, xhi::Float64, ylo::Float64, yhi::Float64)
    mx = xlo + 0.37 * (xhi - xlo)
    my = ylo + 0.37 * (yhi - ylo)
    return [
        (xlo, mx, ylo, my),
        (mx, xhi, ylo, my),
        (xlo, mx, my, yhi),
        (mx, xhi, my, yhi),
    ]
end

# Plain Newton, with optional box restriction: if a step leaves the box,
# halve the step until it stays inside (this keeps the iteration local).
function newton_plain(c0::ComplexF64, maxiter::Int, box::Union{Nothing,Tuple{Float64,Float64,Float64,Float64}})
    c = c0
    for _ in 1:maxiter
        f, df = orbit_f_der(c)
        if f == 0.0
            return c
        end
        if df == 0.0 || !isfinite(abs(f)) || !isfinite(abs(df))
            return nothing
        end
        step = f / df
        if abs(step) <= 1.0e-14
            return c - step
        end
        nc = c - step
        if box !== nothing
            (xlo, xhi, ylo, yhi) = box
            scale = 1.0
            while (nc.re < xlo || nc.re > xhi || nc.im < ylo || nc.im > yhi) && scale > 1.0e-6
                scale *= 0.5
                nc = c - scale * step
            end
            if scale <= 1.0e-6
                return nothing
            end
        end
        c = nc
        if abs(c) > 20.0
            return nothing
        end
    end
    f, _ = orbit_f_der(c)
    return abs(f) < 1.0e-6 ? c : nothing
end

function polish_in_box(box::Tuple{Float64,Float64,Float64,Float64})
    (xlo, xhi, ylo, yhi) = box
    cx = (xlo + xhi) / 2.0
    cy = (ylo + yhi) / 2.0
    starts = ComplexF64[]
    push!(starts, complex(cx, cy))
    for fx in (0.25, 0.5, 0.75)
        for fy in (0.25, 0.5, 0.75)
            push!(starts, complex(xlo + fx * (xhi - xlo), ylo + fy * (yhi - ylo)))
        end
    end
    for s in starts
        r = newton_plain(s, 100, box)
        if r !== nothing && xlo - 1.0e-9 <= r.re <= xhi + 1.0e-9 && ylo - 1.0e-9 <= r.im <= yhi + 1.0e-9
            return r
        end
    end
    # Unrestricted Newton from every start as a last resort, accept only if inside.
    for s in starts
        r = newton_plain(s, 200, nothing)
        if r !== nothing && xlo - 1.0e-9 <= r.re <= xhi + 1.0e-9 && ylo - 1.0e-9 <= r.im <= yhi + 1.0e-9
            return r
        end
    end
    return nothing
end

function refine_real(c0::Float64)
    c = c0
    for _ in 1:100
        z = 0.0
        dz = 0.0
        for _ in 1:NPERIOD
            dz = 2.0 * z * dz + 1.0
            z = z * z + c
        end
        if z == 0.0
            return c
        end
        if dz == 0.0 || !isfinite(abs(z))
            return nothing
        end
        step = z / dz
        if abs(step) <= 1.0e-14
            return c - step
        end
        c -= step
    end
    return nothing
end

# Subdivide until each leaf has winding 1 (or is tiny), then polish.
function find_all_roots()
    leaves = Tuple{Float64,Float64,Float64,Float64,Int}[]
    stack = Tuple{Float64,Float64,Float64,Float64}[(-2.0, 2.0, -2.0, 2.0)]
    while !isempty(stack)
        rect = pop!(stack)
        (xlo, xhi, ylo, yhi) = rect
        w = winding_rect(xlo, xhi, ylo, yhi)
        if w == 0
            continue
        end
        width = xhi - xlo
        if w == 1 && width <= 1.0e-4
            push!(leaves, (xlo, xhi, ylo, yhi, w))
            continue
        end
        if width < 1.0e-6
            push!(leaves, (xlo, xhi, ylo, yhi, w))
            continue
        end
        for sub in split_rect(xlo, xhi, ylo, yhi)
            push!(stack, sub)
        end
    end
    println("leaves: $(length(leaves)), total winding: $(sum(l[5] for l in leaves))")
    roots = ComplexF64[]
    failed = Tuple{Float64,Float64,Float64,Float64,Int}[]
    for leaf in leaves
        box = (leaf[1], leaf[2], leaf[3], leaf[4])
        r = polish_in_box(box)
        if r === nothing
            push!(failed, leaf)
        else
            push!(roots, r)
        end
    end
    println("polished from leaves: $(length(roots)), failed leaves: $(length(failed))")
    # Failed leaves: subdivide further and retry, until the box is tiny.
    pending = Tuple{Float64,Float64,Float64,Float64}[]
    for leaf in failed
        push!(pending, (leaf[1], leaf[2], leaf[3], leaf[4]))
    end
    while !isempty(pending)
        box = pop!(pending)
        (xlo, xhi, ylo, yhi) = box
        r = polish_in_box(box)
        if r !== nothing
            push!(roots, r)
            continue
        end
        if xhi - xlo <= 1.0e-7
            println("unresolved leaf: $box")
            continue
        end
        for sub in split_rect(xlo, xhi, ylo, yhi)
            if winding_rect(sub[1], sub[2], sub[3], sub[4]) > 0
                push!(pending, sub)
            end
        end
    end
    return roots
end

function main()
    roots = find_all_roots()
    # Deduplicate.
    uniq = ComplexF64[]
    for r in roots
        if all(abs(r - q) > 1.0e-9 for q in uniq)
            push!(uniq, r)
        end
    end
    println("unique roots: $(length(uniq))")
    centres = ComplexF64[]
    for r in uniq
        vals = orbit_values(r)
        # Exact period 12: no earlier z_k (k < 12) may be zero.
        if any(abs(vals[k]) < 1.0e-8 for k in 1:(NPERIOD - 1))
            continue
        end
        # Snap real roots: if imaginary part is tiny, refine on the real axis.
        if abs(r.im) < 1.0e-9
            rr = refine_real(r.re)
            if rr !== nothing
                push!(centres, complex(rr, 0.0))
                continue
            end
            push!(centres, complex(r.re, 0.0))
        else
            push!(centres, r)
        end
    end
    println("centres period 12: $(length(centres))")
    real_count = count(c -> c.im == 0.0, centres)
    println("real centres: $real_count")
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            if c.im == 0.0
                @printf(io, "%.18f,%.18f\n", c.re, 0.0)
            else
                @printf(io, "%.18f,%.18f\n", c.re, c.im)
            end
        end
    end
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}", length(centres), real_count)
    end
end

main()
