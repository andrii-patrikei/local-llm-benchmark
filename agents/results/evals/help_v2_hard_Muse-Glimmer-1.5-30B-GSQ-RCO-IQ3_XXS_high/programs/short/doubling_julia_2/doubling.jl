using Printf

# Superstable period-doubling parameters for f(x) = 1 - a*x^4, x0 = 0.
# a(n) is the smallest a whose first return to 0 is after exactly 2^n steps.
# We compute a(1)..a(16) in BigFloat (the first ten are written out;
# the extra ones are used only to extrapolate the limits).

setprecision(BigFloat, 256)

# Small check of Julia's column-major storage on a 3 x 4 pattern.
function test_column_major()
    M = reshape(BigFloat(1):BigFloat(12), 3, 4)
    # Linear indices run down the first column, then the second, etc.
    if !(M[1, 1] == 1 && M[2, 1] == 2 && M[3, 1] == 3 && M[1, 2] == 4 &&
        M[2, 2] == 5 && M[3, 2] == 6 && M[1, 3] == 7 && M[3, 4] == 12)
        error("column-major test failed")
    end
    return true
end

# Final value x_steps after `steps` iterates starting from x0 = 0.
function orbit_final(a::BigFloat, steps::Int)
    x = BigFloat(0)
    for _ in 1:steps
        x2 = x * x
        x = 1 - a * x2 * x2
    end
    return x
end

# First k with |x_k| <= thresh, or -1 if none up to N.
function first_return(a::BigFloat, N::Int, thresh::BigFloat)
    x = BigFloat(0)
    for k in 1:N
        x2 = x * x
        x = 1 - a * x2 * x2
        if abs(x) <= thresh
            return k
        end
    end
    return -1
end

# Bisection on [lo, hi], assuming orbit_final(lo) and orbit_final(hi)
# have opposite signs.  `flo` is orbit_final(lo).
function bisect_root(N::Int, lo::BigFloat, hi::BigFloat, flo::BigFloat, tol::BigFloat)
    for _ in 1:200
        if hi - lo <= tol
            break
        end
        mid = (lo + hi) / 2
        fm = orbit_final(mid, N)
        if fm == 0
            return mid
        end
        if flo * fm < 0
            hi = mid
        else
            lo = mid
            flo = fm
        end
    end
    return (lo + hi) / 2
end

# Smallest root of x_{2^n}(a) greater than the previous a(n-1) whose
# first return is exactly 2^n.  The bracket is found by scanning upward
# in steps of about one twentieth of the expected gap, using the
# previous gap divided by the previous delta as the gap estimate.
function find_next(n::Int, avals::Vector{BigFloat})
    N = 1 << n
    prev = avals[end]
    tol = BigFloat("1e-34")
    if n == 2
        step = BigFloat("0.01")
        start = prev + BigFloat("0.001")
        limit = BigFloat("2.0")
    else
        if n == 3
            gap_est = (prev - avals[end - 1]) / BigFloat(7)
        else
            d_prev = avals[end] - avals[end - 1]
            delta_prev = (avals[end - 1] - avals[end - 2]) / d_prev
            gap_est = d_prev / delta_prev
        end
        step = gap_est / BigFloat(20)
        start = prev + step / 2
        limit = prev + gap_est * BigFloat(20)
    end
    cur = start
    fcur = orbit_final(cur, N)
    while cur < limit
        nxt = cur + step
        fnxt = orbit_final(nxt, N)
        if fnxt == 0
            return nxt
        end
        if fcur * fnxt < 0
            r = bisect_root(N, cur, nxt, fcur, tol)
            if first_return(r, N, BigFloat("1e-12")) == N
                return r
            end
            # A root of a smaller period: skip it and keep scanning.
        end
        cur = nxt
        fcur = fnxt
    end
    error("no root found for n = $n")
end

function compute_avals(max_n::Int)
    avals = BigFloat[BigFloat(1)]  # a(1) = 1 exactly
    for n in 2:max_n
        push!(avals, find_next(n, avals))
    end
    return avals
end

# delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)), for n >= 3.
function delta_value(avals::Vector{BigFloat}, n::Int)
    return (avals[n - 1] - avals[n - 2]) / (avals[n] - avals[n - 1])
end

# Geometric-tail estimate of the limit from a(n) and delta(n):
# a_inf ~ a(n) + (a(n)-a(n-1)) / (delta(n) - 1).
function tail_estimate(avals::Vector{BigFloat}, n::Int)
    dn = avals[n] - avals[n - 1]
    return avals[n] + dn / (delta_value(avals, n) - 1)
end

# Richardson-style extrapolation from the last three values of a
# geometrically converging sequence; falls back to the last value.
function extrapolate_last_three(v::Vector{BigFloat})
    d1 = v[end - 1] - v[end - 2]
    d2 = v[end] - v[end - 1]
    if d1 != 0
        r = d2 / d1
        if 0 < r < BigFloat("0.9")
            return v[end] + d2 * r / (1 - r)
        end
    end
    return v[end]
end

function main()
    test_column_major()
    avals = compute_avals(16)

    # steps.csv: n = 1..10, a to 30 decimal places, delta to 30 places
    # (0 for n = 1 and 2).
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            a_str = @sprintf("%.30f", avals[n])
            if n <= 2
                println(io, "$n,$a_str,0")
            else
                d_str = @sprintf("%.30f", delta_value(avals, n))
                println(io, "$n,$a_str,$d_str")
            end
        end
    end

    # Limits, extrapolated from the last three deltas / tail estimates.
    deltas = BigFloat[delta_value(avals, n) for n in 3:16]
    tails = BigFloat[tail_estimate(avals, n) for n in 4:16]
    limit_delta = extrapolate_last_three(deltas)
    limit_a = extrapolate_last_three(tails)

    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.15f", limit_delta)), \"limit\": $(@sprintf("%.20f", limit_a))}")
    end
end

main()
