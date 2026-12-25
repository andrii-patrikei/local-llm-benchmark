using Printf

const PERIOD = haskey(ENV, "PERIOD") ? parse(Int, ENV["PERIOD"]) : 12

# Scaled complex value: mantissa * 2^e, with 1 <= |mantissa| < 2 (or zero).
function normalize_scaled(m::Complex{T}, e::Int) where {T<:AbstractFloat}
    if m == zero(Complex{T})
        return (zero(Complex{T}), 0)
    end
    while abs(m) >= 2
        m /= 2
        e += 1
    end
    while abs(m) < 1
        m *= 2
        e -= 1
    end
    return (m, e)
end

# Add an ordinary (unscaled) term y to pm * 2^pe. Returns normalized scaled pair.
function add_unscaled(pm::Complex{T}, pe::Int, y::Complex{T}) where {T<:AbstractFloat}
    if pe >= 60
        return normalize_scaled(pm, pe)
    elseif pe <= -60
        return normalize_scaled(y, 0)
    end
    # y * 2^(-pe), by repeated halving/doubling.
    ys = y
    if pe > 0
        for _ in 1:pe
            ys /= 2
        end
    else
        for _ in 1:(-pe)
            ys *= 2
        end
    end
    return normalize_scaled(pm + ys, pe)
end

# Phase (mantissa) of z_PERIOD(c), computed with scaled arithmetic so no overflow.
function orbit_phase(c::Complex{Float64}, n::Int)
    xm, xe = zero(Complex{Float64}), 0
    for _ in 1:n
        if xm == zero(Complex{Float64})
            xm, xe = c, 0
        else
            pm = xm * xm
            pe = 2 * xe
            if pe >= 60
                xm, xe = normalize_scaled(pm, pe)
            elseif pe <= -60
                xm, xe = normalize_scaled(c, 0)
            else
                xm, xe = add_unscaled(pm, pe, c)
            end
        end
    end
    return xm
end

# Ratio z_n'(c) / z_n(c), computed with scaled arithmetic for x and its derivative.
function orbit_ratio(c::Complex{T}, n::Int) where {T<:AbstractFloat}
    xm, xe = zero(Complex{T}), 0
    dm, de = zero(Complex{T}), 0
    for _ in 1:n
        # derivative update first, using old x.
        if xm == zero(Complex{T})
            dm, de = one(Complex{T}), 0
        else
            pm = 2 * xm * dm
            pe = xe + de
            dm, de = add_unscaled(pm, pe, one(Complex{T}))
        end
        # x update.
        if xm == zero(Complex{T})
            xm, xe = c, 0
        else
            pm = xm * xm
            pe = 2 * xe
            xm, xe = add_unscaled(pm, pe, c)
        end
    end
    if xm == zero(Complex{T})
        return Complex{T}(T(2)^1024, zero(T))  # f = 0 exactly; Newton step ~ 0
    end
    d = de - xe
    return (dm / xm) * (T(2)^d)
end

# Plain (unscaled) orbit value, for residual checks near a root.
function orbit_value(c::Complex{T}, n::Int) where {T<:AbstractFloat}
    x = zero(Complex{T})
    for _ in 1:n
        x = x * x + c
    end
    return x
end

function newton_float64(start::Complex{Float64}, n::Int)
    z = start
    for _ in 1:60
        r = orbit_ratio(z, n)
        if r == Inf || abs(r) == 0
            return (z, false)
        end
        step = 1 / r
        z -= step
        if abs(step) < 1e-14
            return (z, abs(orbit_value(z, n)) < 1e-10)
        end
    end
    return (z, abs(orbit_value(z, n)) < 1e-10)
end

# Winding number of z_n along the boundary of a box, by adaptive phase subdivision.
function winding_count(box::NTuple{4,Float64}, n::Int)
    xlo, xhi, ylo, yhi = box
    corners = [(xlo + 0im, ylo), (xhi + 0im, ylo), (xhi + 0im, yhi), (xlo + 0im, yhi)]
    # Build corner complex numbers properly.
    pts = [Complex{Float64}(xlo, ylo), Complex{Float64}(xhi, ylo),
           Complex{Float64}(xhi, yhi), Complex{Float64}(xlo, yhi)]
    phases = [angle(orbit_phase(p, n)) for p in pts]
    total = 0.0
    for edge in 1:4
        a = pts[edge]
        b = pts[edge % 4 + 1]
        pa = phases[edge]
        pb = phases[edge % 4 + 1]
        # stack of segments (a, b, phase_a, phase_b)
        stack = [(a, b, pa, pb)]
        guard = 0
        while !isempty(stack)
            (sa, sb, sap, sbp) = pop!(stack)
            guard += 1
            if guard > 200000
                println("guard exceeded box=$box edge=$edge segment=($sa,$sb) phases=($sap,$sbp)")
                error("winding subdivision guard exceeded")
            end
            mid = (sa + sb) / 2
            pmid = angle(orbit_phase(mid, n))
            d1 = pmid - sap
            while d1 <= -pi
                d1 += 2pi
            end
            while d1 > pi
                d1 -= 2pi
            end
            d2 = sbp - pmid
            while d2 <= -pi
                d2 += 2pi
            end
            while d2 > pi
                d2 -= 2pi
            end
            if abs(d1) < 0.05 && abs(d2) < 0.05
                total += d1 + d2
            else
                push!(stack, (sa, mid, sap, pmid))
                push!(stack, (mid, sb, pmid, sbp))
            end
        end
    end
    val = total / (2pi)
    cnt = round(Int, val)
    if abs(val - cnt) > 0.15
        error("winding number not near an integer: $val")
    end
    return cnt
end

function subboxes(box::NTuple{4,Float64})
    xlo, xhi, ylo, yhi = box
    xm = (xlo + xhi) / 2
    ym = (ylo + yhi) / 2
    return [(xlo, xm, ylo, ym), (xm, xhi, ylo, ym),
            (xlo, xm, ym, yhi), (xm, xhi, ym, yhi)]
end

function process_box(box::NTuple{4,Float64}, n::Int, roots::Vector{Complex{Float64}})
    cnt = winding_count(box, n)
    if cnt == 0
        return
    end
    if cnt == 1
        centre = Complex{Float64}((box[1] + box[2]) / 2, (box[3] + box[4]) / 2)
        z, ok = newton_float64(centre, n)
        inside = ok && box[1] - 1e-9 <= real(z) <= box[2] + 1e-9 &&
                 box[3] - 1e-9 <= imag(z) <= box[4] + 1e-9
        if inside
            push!(roots, z)
            return
        end
        # Newton failed or jumped outside: split further.
        if (box[2] - box[1]) < 1e-9
            if ok
                push!(roots, z)
            end
            return
        end
        for sub in subboxes(box)
            process_box(sub, n, roots)
        end
        return
    end
    for sub in subboxes(box)
        process_box(sub, n, roots)
    end
end

# BigFloat Newton polish. Returns (value, ok).
function newton_bigfloat(start::Complex{BigFloat}, n::Int)
    z = start
    for _ in 1:60
        r = orbit_ratio(z, n)
        if !isfinite(real(r)) || !isfinite(imag(r)) || abs(r) == 0
            return (z, false)
        end
        step = 1 / r
        z -= step
        if abs(step) < BigFloat(1e-30)
            return (z, abs(orbit_value(z, n)) < BigFloat(1e-25))
        end
    end
    return (z, abs(orbit_value(z, n)) < BigFloat(1e-25))
end

# Real-axis Newton polish (for snapping real roots exactly).
function newton_real(start::BigFloat, n::Int)
    x = start
    for _ in 1:60
        # derivative by plain recurrence.
        xx = BigFloat(0)
        d = BigFloat(0)
        for _ in 1:n
            d = 2 * xx * d + 1
            xx = xx * xx + x
        end
        if d == 0
            return (x, false)
        end
        step = xx / d
        x -= step
        if abs(step) < BigFloat(1e-30)
            # recompute residual
            xx = BigFloat(0)
            for _ in 1:n
                xx = xx * xx + x
            end
            return (x, abs(xx) < BigFloat(1e-25))
        end
    end
    xx = BigFloat(0)
    for _ in 1:n
        xx = xx * xx + x
    end
    return (x, abs(xx) < BigFloat(1e-25))
end

function main()
    n = PERIOD
    setprecision(BigFloat, 128)
    roots = Complex{Float64}[]
    process_box((-2.13, 1.87, -2.13, 1.87), n, roots)
    println("raw roots: ", length(roots))

    # Polish each in BigFloat, deduplicate, filter primitive period.
    polished = Complex{BigFloat}[]
    for r in roots
        z, ok = newton_bigfloat(Complex{BigFloat}(BigFloat(r.re), BigFloat(r.im)), n)
        if !ok
            println("polish failed for ", r)
        else
            push!(polished, z)
        end
    end
    # sort by real then imag for stable dedup
    sort!(polished, by = z -> (real(z), imag(z)))
    dedup = Complex{BigFloat}[]
    for z in polished
        if isempty(dedup) || abs(z - dedup[end]) > BigFloat(1e-9)
            push!(dedup, z)
        end
    end
    println("dedup: ", length(dedup))

    centres = Complex{BigFloat}[]
    for z in dedup
        # snap to real axis if close and real polish succeeds
        if abs(imag(z)) < BigFloat(1e-10)
            xr, ok = newton_real(real(z), n)
            if ok
                z = Complex{BigFloat}(xr, BigFloat(0))
            end
        end
        # check z1..z11 not zero (BigFloat orbit)
        x = BigFloat(0)
        bad = false
        for k in 1:(n - 1)
            x = x * x + z  # this is z_k as a complex? use complex recurrence below
        end
        # redo properly with complex arithmetic
        xc = Complex{BigFloat}(0)
        bad = false
        for k in 1:(n - 1)
            xc = xc * xc + z
            if abs(xc) < BigFloat(1e-18)
                bad = true
                break
            end
        end
        if !bad
            push!(centres, z)
        end
    end
    println("centres: ", length(centres))

    realcount = count(z -> imag(z) == 0, centres)
    open("centres.csv", "w") do io
        println(io, "x,y")
        for z in centres
            # at least 15 decimal places
            println(io, @sprintf("%.18f,%.18f", Float64(real(z)), Float64(imag(z))))
        end
    end
    open("results.json", "w") do io
        println(io, "{\"centres\": $(length(centres)), \"real\": $realcount}")
    end
end

main()
