# Centres of period 12 in the Mandelbrot set.
# z0 = 0, z(k) = z(k-1)^2 + c.  We find all c with z12 = 0 and
# z1..z11 != 0.  Roots of z12 are isolated by counting them in
# rectangles with the argument principle (winding number of z12
# around the rectangle), subdividing rectangles, and polishing
# each isolated root with Newton iteration.  Roots whose orbit
# returns to 0 earlier are then discarded.

using Printf

# Evaluate P_n(c) = z_n(c) with the magnitude capped at 1e4.
# Capping by a positive real factor does not change the argument
# of z at that step, and once |z| is large the term +c is
# negligible for the argument, so the argument of the capped
# iteration tracks the argument of the true P_n.  This avoids
# overflow for c far outside the Mandelbrot set, where the
# orbit escapes doubly-exponentially.  Used only for winding
# counts (arguments), never for Newton.
function eval_p_capped(c::ComplexF64, n::Int)::ComplexF64
    z = 0.0 + 0.0im
    for _ in 1:n
        z = z * z + c
        az = abs(z)
        if az > 1.0e4
            z *= 1.0e4 / az
        end
    end
    return z
end

# Evaluate P_n(c) and dP_n/dc.  Returns (value, derivative).
# Assumes the orbit stays finite; callers check finiteness.
function eval_p_deriv(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    for _ in 1:n
        dz = 2.0 * z * dz + 1.0
        z = z * z + c
    end
    return z, dz
end

# The orbit z1..zn for c (used to test primitivity).
function orbit_values(c::ComplexF64, n::Int)::Vector{ComplexF64}
    vals = Vector{ComplexF64}(undef, n)
    z = 0.0 + 0.0im
    for k in 1:n
        z = z * z + c
        vals[k] = z
    end
    return vals
end

# Principal angle from Pa to Pb, in (-pi, pi].
function angle_from(Pa::ComplexF64, Pb::ComplexF64)::Float64
    w = Pb * conj(Pa)
    return atan(imag(w), real(w))
end

# Sum of argument changes along the segment pa -> pb.  Every
# segment is split at its midpoint and both halves are checked;
# a segment is only accepted once it is short (<= 5e-4) and
# both half-segments change by at most 0.6 rad.  This catches
# a root close to the segment, where the argument swings and
# returns, which endpoint angles alone would miss.  Returns
# (total_angle, ok); ok=false if a sample value is exactly zero.
function edge_angle(pa::ComplexF64, pb::ComplexF64,
                   Pa::ComplexF64, Pb::ComplexF64, depth::Int)
    if Pa == 0.0 + 0.0im || Pb == 0.0 + 0.0im
        return 0.0, false
    end
    if depth >= 22
        return angle_from(Pa, Pb), true
    end
    pm = (pa + pb) / 2.0
    Pm = eval_p_capped(pm, CURRENT_N[])
    if Pm == 0.0 + 0.0im
        return 0.0, false
    end
    d1 = angle_from(Pa, Pm)
    d2 = angle_from(Pm, Pb)
    if abs(pb - pa) <= 5.0e-4 && abs(d1) <= 0.6 && abs(d2) <= 0.6
        return d1 + d2, true
    end
    a1, ok1 = edge_angle(pa, pm, Pa, Pm, depth + 1)
    if !ok1
        return 0.0, false
    end
    a2, ok2 = edge_angle(pm, pb, Pm, Pb, depth + 1)
    if !ok2
        return 0.0, false
    end
    return a1 + a2, true
end

# Winding number of P_n around the rectangle, traversed CCW.
# Returns (count, ok).  ok=false if the count looks unreliable.
function winding_count(x1::Float64, x2::Float64,
                      y1::Float64, y2::Float64, n::Int)
    corners = [(x1 + y1 * im), (x2 + y1 * im),
               (x2 + y2 * im), (x1 + y2 * im)]
    total = 0.0
    for i in 1:4
        pa = corners[i]
        pb = corners[i == 4 ? 1 : i + 1]
        Pa = eval_p_capped(pa, n)
        Pb = eval_p_capped(pb, n)
        a, ok = edge_angle(pa, pb, Pa, Pb, 0)
        if !ok
            return 0, false
        end
        total += a
    end
    val = total / (2.0 * pi)
    cnt = round(val)
    if abs(val - cnt) > 0.15
        return 0, false
    end
    return Int(cnt), true
end

# Newton iteration for P_n(c) = 0 starting from c0.
# Returns (root, success).
function newton_root(c0::ComplexF64, n::Int)
    c = c0
    for _ in 1:80
        z, dz = eval_p_deriv(c, n)
        if !isfinite(z) || !isfinite(dz) || dz == 0.0 + 0.0im
            return c, false
        end
        if abs(z) > 1.0e12
            return c, false
        end
        step = z / dz
        c -= step
        if abs(step) <= 5.0e-16
            break
        end
    end
    # One final check / polish pass.
    z, dz = eval_p_deriv(c, n)
    if !isfinite(z) || dz == 0.0 + 0.0im
        return c, false
    end
    step = z / dz
    if abs(step) > 1.0e-12
        c -= step
        z2, _ = eval_p_deriv(c, n)
        if abs(z2) > 1.0e-9
            return c, false
        end
    end
    # Snap to the real axis if the imaginary part is negligible,
    # then polish on the real axis so y comes out exactly zero.
    if abs(imag(c)) < 1.0e-11
        c = real(c) + 0.0im
        for _ in 1:10
            zr, dzr = eval_p_deriv(c, n)
            if dzr == 0.0 + 0.0im
                break
            end
            s = zr / dzr
            c -= s
            if abs(s) <= 5.0e-16
                break
            end
        end
    end
    zf, _ = eval_p_deriv(c, n)
    if !isfinite(zf) || abs(zf) > 1.0e-9
        return c, false
    end
    return c, true
end

# Subdivide a rectangle at the given fraction and process the
# four sub-rectangles.
function subdivide_box(x1::Float64, x2::Float64,
                       y1::Float64, y2::Float64,
                       n::Int, roots::Vector{ComplexF64},
                       frac::Float64)
    xs = x1 + frac * (x2 - x1)
    ys = y1 + frac * (y2 - y1)
    process_box(x1, xs, y1, ys, n, roots, frac)
    process_box(xs, x2, y1, ys, n, roots, frac)
    process_box(x1, xs, ys, y2, n, roots, frac)
    process_box(xs, x2, ys, y2, n, roots, frac)
    return nothing
end

# Process one rectangle: count roots, isolate and polish.
function process_box(x1::Float64, x2::Float64,
                    y1::Float64, y2::Float64,
                    n::Int, roots::Vector{ComplexF64},
                    frac::Float64)
    cnt, ok = winding_count(x1, x2, y1, y2, n)
    if !ok
        # Boundary / unreliable count: subdivide with a different
        # split fraction so a root on a boundary becomes interior.
        alt = frac == 0.513 ? 0.43 : 0.513
        subdivide_box(x1, x2, y1, y2, n, roots, alt)
        return nothing
    end
    if cnt == 0
        return nothing
    end
    size = max(x2 - x1, y2 - y1)
    if cnt == 1 && size <= 0.016
        centre = ((x1 + x2) / 2.0) + ((y1 + y2) / 2.0) * im
        c, success = newton_root(centre, n)
        if success && x1 - 1.0e-9 <= real(c) <= x2 + 1.0e-9 &&
           y1 - 1.0e-9 <= imag(c) <= y2 + 1.0e-9
            push!(roots, c)
            return nothing
        end
        # Newton jumped or failed: subdivide further.
        subdivide_box(x1, x2, y1, y2, n, roots, frac)
        return nothing
    end
    subdivide_box(x1, x2, y1, y2, n, roots, frac)
    return nothing
end

# Find all roots of P_n, using an initial grid of odd size so
# that the real axis (y = 0) and x = 0 lie inside cells rather
# than on cell boundaries.
function find_all_roots(n::Int)::Vector{ComplexF64}
    CURRENT_N[] = n
    roots = ComplexF64[]
    ng = 65
    dx = 4.0 / ng
    for i in 1:ng
        x1 = -2.0 + (i - 1) * dx
        x2 = x1 + dx
        for j in 1:ng
            y1 = -2.0 + (j - 1) * dx
            y2 = y1 + dx
            process_box(x1, x2, y1, y2, n, roots, 0.513)
        end
    end
    return roots
end

# Sort roots and remove duplicates closer than 1e-8.
function dedupe_roots(roots::Vector{ComplexF64})::Vector{ComplexF64}
    sort!(roots, by = c -> (real(c), imag(c)))
    kept = ComplexF64[]
    for c in roots
        if !isempty(kept) && abs(c - kept[end]) < 1.0e-8
            continue
        end
        push!(kept, c)
    end
    return kept
end

# Keep only roots with z1..z(n-1) all nonzero (exact period n).
function primitive_roots(roots::Vector{ComplexF64}, n::Int)::Vector{ComplexF64}
    kept = ComplexF64[]
    for c in roots
        vals = orbit_values(c, n - 1)
        primitive = true
        for v in vals
            if abs(v) < 1.0e-8
                primitive = false
                break
            end
        end
        if primitive
            push!(kept, c)
        end
    end
    return kept
end

# Holder for the period used inside edge_angle (which is called
# from winding_count, which already receives n, but the recursive
# helper needs it without threading it through every call).
const CURRENT_N = Ref{Int}(12)

function main()
    n = 12
    raw = find_all_roots(n)
    uniq = dedupe_roots(raw)
    prim = primitive_roots(uniq, n)
    nreal = 0
    for c in prim
        if imag(c) == 0.0
            nreal += 1
        end
    end
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in prim
            y = imag(c) == 0.0 ? 0.0 : imag(c)
            @printf(io, "%.17f,%.17f\n", real(c), y)
        end
    end
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n",
                length(prim), nreal)
    end
    println("raw roots: ", length(raw))
    println("unique roots of z12: ", length(uniq))
    println("primitive period 12: ", length(prim))
    println("real: ", nreal)
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
