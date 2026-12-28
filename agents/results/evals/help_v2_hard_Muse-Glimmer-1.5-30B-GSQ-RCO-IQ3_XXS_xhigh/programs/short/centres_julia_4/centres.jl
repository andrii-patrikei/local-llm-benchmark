# Centres of period 12 for z -> z^2 + c, z0 = 0.
# A centre satisfies z12 = 0 with z1..z11 != 0.
# z12 as a polynomial in c has degree 2^11 = 2048, so there are
# 2048 roots in total (counting all periods dividing 12).
# The period-12 centres are those roots with no earlier return.
#
# Method:
#   1. Plain Newton iteration on z12(c) from a grid of starting
#      points.  The iteration is started from the partial iterate
#      when |z| exceeds 20, which empirically pulls most starts
#      towards a root.
#   2. Deflated Newton iteration, using the roots already found,
#      started from random perturbations of known roots.  The
#      deflated iteration uses
#          step = 1 / (F'(c)/F(c) - sum_{known} 1/(c - r))
#      which is Newton iteration for F(c) / prod_{known} (c - r).
#      This finds the remaining roots, which cluster near c = -2
#      and are too close together for the plain grid.
#   3. Polish every root with Newton iteration until the step is
#      below 1e-15, snap real roots to y = 0, and keep only the
#      roots with z1..z11 all non-zero.
#
# Grid points are generated with explicit ix, iy loops; no
# two-dimensional array is indexed, so the column-major storage
# order of Julia arrays cannot mix up rows and columns.

using Random
using Printf

# Value and derivative of z_n(c) by iteration.
# If |z| exceeds 20 the partial iterate (and its derivative) is
# returned; this is only a heuristic for the search iterations.
# Near a genuine root the orbit stays bounded, so the full
# iteration is used there.
function value_and_derivative(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    d = 0.0 + 0.0im
    for _ in 1:n
        if abs(z) > 20.0
            return z, d
        end
        d = 2.0 * z * d + 1.0
        z = z * z + c
    end
    return z, d
end

# Full value z_n(c), with a safety cap for far-away points.
# Returns a large value when the orbit escapes.
function full_value(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for _ in 1:n
        if abs(z) > 10000.0
            return z
        end
        z = z * z + c
    end
    return z
end

# Plain Newton iteration for z_n(c) = 0.
function newton_root(c0::ComplexF64, n::Int)
    c = c0
    for _ in 1:40
        f, df = value_and_derivative(c, n)
        if abs(f) < 1e-12
            return c, true
        end
        if df == 0.0 + 0.0im
            return c, false
        end
        c -= f / df
        if abs(c) > 5.0
            return c, false
        end
    end
    return c, abs(value_and_derivative(c, n)[1]) < 1e-10
end

# Newton polish until the step is below 1e-15.
function polish_root(c0::ComplexF64, n::Int)
    c = c0
    for _ in 1:30
        f, df = value_and_derivative(c, n)
        if abs(f) < 1e-15
            return c
        end
        if df == 0.0 + 0.0im
            return c
        end
        step = f / df
        c -= step
        if abs(step) < 1e-15
            return c
        end
    end
    return c
end

# Newton polish for a real root, staying on the real axis.
function polish_real_root(x0::Float64, n::Int)
    x = x0
    for _ in 1:30
        z = 0.0
        d = 0.0
        for _ in 1:n
            d = 2.0 * z * d + 1.0
            z = z * z + x
        end
        if abs(z) < 1e-15
            return x
        end
        if d == 0.0
            return x
        end
        step = z / d
        x -= step
        if abs(step) < 1e-15
            return x
        end
    end
    return x
end

# Remove duplicates, keeping one representative per root.
# Roots are sorted by (real, imag); distinct roots are at
# least about 7e-6 apart, so a 1e-6 tolerance is safe.
function dedup_sorted(roots::Vector{ComplexF64})
    sort!(roots, by = c -> (real(c), imag(c)))
    uniq = ComplexF64[]
    for c in roots
        duplicate = false
        for u in reverse(uniq)
            if real(c) - real(u) > 1e-6
                break
            end
            if abs(c - u) <= 1e-6
                duplicate = true
                break
            end
        end
        if !duplicate
            push!(uniq, c)
        end
    end
    return uniq
end

# Plain Newton search from a square grid [-2, 2] x [-2, 2].
function grid_roots(step::Float64, n::Int)
    roots = ComplexF64[]
    nx = Int(round(4.0 / step)) + 1
    for ix in 0:(nx - 1)
        for iy in 0:(nx - 1)
            c, ok = newton_root(complex(-2.0 + step * ix, -2.0 + step * iy), n)
            if ok && abs(full_value(c, n)) < 1e-10
                push!(roots, c)
            end
        end
    end
    return dedup_sorted(roots)
end

# Deflated Newton iteration for the roots not yet known.
function deflated_newton(c0::ComplexF64, known::Vector{ComplexF64}, n::Int)
    c = c0
    for _ in 1:60
        f, df = value_and_derivative(c, n)
        if f == 0.0 + 0.0im
            break
        end
        s = 0.0 + 0.0im
        for r in known
            d = c - r
            if abs(d) > 1e-12
                s += 1.0 / d
            end
        end
        denom = df / f - s
        if denom == 0.0 + 0.0im
            return c, false
        end
        c -= 1.0 / denom
        if abs(c) > 5.0
            return c, false
        end
    end
    return newton_root(c, n)
end

# Is c a verified root distinct from all known roots?
function is_new_root(c::ComplexF64, known::Vector{ComplexF64}, n::Int)
    if abs(full_value(c, n)) >= 1e-10
        return false
    end
    for r in known
        if abs(c - r) <= 1e-6
            return false
        end
    end
    return true
end

# Perturbation search: start deflated Newton from random
# perturbations of known roots, adding every new root found.
# Perturbation radii are log-uniform between 10^emin and 10^emax.
function perturbation_search(known::Vector{ComplexF64}, n::Int,
                            target::Int, rng::MersenneTwister,
                            max_trials::Int, emin::Float64, emax::Float64)
    trials = 0
    while length(known) < target && trials < max_trials
        trials += 1
        base = known[rand(rng, 1:length(known))]
        radius = 10.0^(emin + (emax - emin) * rand(rng))
        theta = 2.0 * pi * rand(rng)
        start = base + complex(radius * cos(theta), radius * sin(theta))
        c, ok = deflated_newton(start, known, n)
        if ok && is_new_root(c, known, n)
            push!(known, c)
        end
    end
    return known
end

# Deflated Newton search from a rectangular grid of starts.
function deflated_grid_search(known::Vector{ComplexF64}, n::Int, target::Int,
                             x0::Float64, x1::Float64, y0::Float64, y1::Float64,
                             step::Float64)
    nx = Int(round((x1 - x0) / step)) + 1
    ny = Int(round((y1 - y0) / step)) + 1
    for ix in 0:(nx - 1)
        for iy in 0:(ny - 1)
            if length(known) >= target
                return known
            end
            c, ok = deflated_newton(complex(x0 + step * ix, y0 + step * iy), known, n)
            if ok && is_new_root(c, known, n)
                push!(known, c)
            end
        end
    end
    return known
end

# True period 12: z12 = 0 and none of z1..z11 is zero.
# Lower-period roots have some |z_k| below 1e-10 after polishing,
# period-12 roots have all |z_k| above 0.0015, so 1e-6 is safe.
function is_period12(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for _ in 1:(n - 1)
        z = z * z + c
        if abs(z) < 1e-6
            return false
        end
    end
    z = z * z + c
    return abs(z) < 1e-7
end

function main()
    n = 12
    target = 2048  # degree of z12

    known = grid_roots(0.01, n)

    if length(known) < target
        known = perturbation_search(known, n, target, MersenneTwister(12345),
                                   20000, -4.0, -0.7)
    end
    if length(known) < target
        known = perturbation_search(known, n, target, MersenneTwister(987654),
                                   20000, -5.0, -0.3)
    end
    if length(known) < target
        known = perturbation_search(known, n, target, MersenneTwister(424242),
                                   20000, -3.0, -0.5)
    end
    if length(known) < target
        # Finer plain grid, then perturbation again.
        extra = grid_roots(0.0025, n)
        known = dedup_sorted(vcat(known, extra))
        known = perturbation_search(known, n, target, MersenneTwister(777),
                                   20000, -4.0, -0.7)
    end
    if length(known) < target
        # Deflated search in the dense region near -2.
        known = deflated_grid_search(known, n, target, -2.0, -1.5, -0.5, 0.5, 0.01)
    end
    if length(known) < target
        known = deflated_grid_search(known, n, target, -2.0, 2.0, -2.0, 2.0, 0.05)
    end

    # Polish all roots and snap real roots to y = 0 exactly.
    polished = ComplexF64[]
    for c in known
        p = polish_root(c, n)
        if abs(imag(p)) < 1e-9
            p = complex(polish_real_root(real(p), n), 0.0)
        end
        push!(polished, p)
    end
    polished = dedup_sorted(polished)

    centres = ComplexF64[]
    for c in polished
        if is_period12(c, n)
            push!(centres, c)
        end
    end
    sort!(centres, by = c -> (real(c), imag(c)))

    real_count = count(c -> imag(c) == 0.0, centres)

    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            @printf(io, "%.15f,%.15f\n", real(c), imag(c))
        end
    end

    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n", length(centres), real_count)
    end
end

main()
