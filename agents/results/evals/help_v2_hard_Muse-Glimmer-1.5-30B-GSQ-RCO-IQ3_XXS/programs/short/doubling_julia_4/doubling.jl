using Printf

# Precision: 256 bits (~77 decimal digits), far more than the 25
# digits required.  Forward iteration amplifies rounding errors by
# the same factor that amplifies a perturbation of a, so a modest
# excess of precision is enough to locate the roots reliably.
setprecision(BigFloat, 256)

# Final value of the orbit starting at x0 = 0 after N steps:
# x_k = 1 - a * x_{k-1}^4.
function orbit_final(a::BigFloat, N::Int)
    x = BigFloat(0)
    for _ in 1:N
        x = 1 - a * x^4
    end
    return x
end

# Find a bracket [lo, hi] straddling the first zero of
# orbit_final(a, N) strictly above a_prev.  Starting one step
# above a_prev avoids the zero at a_prev itself (the orbit for
# N = 2^n also returns at the previous parameter, since its
# period divides N).
function first_bracket(N::Int, a_prev::BigFloat, step::BigFloat, max_a::BigFloat)
    a = a_prev + step
    f_prev = orbit_final(a, N)
    while a < max_a
        a_next = a + step
        f_next = orbit_final(a_next, N)
        if f_prev * f_next < 0
            return a, a_next
        end
        a = a_next
        f_prev = f_next
    end
    error("no sign change found for N = $N")
end

# Bisect a sign-change bracket until the midpoint is known to
# well below 1e-25.
function bisect_root(N::Int, lo::BigFloat, hi::BigFloat)
    f_lo = orbit_final(lo, N)
    for _ in 1:200
        mid = (lo + hi) / 2
        f_mid = orbit_final(mid, N)
        if f_lo * f_mid <= 0
            hi = mid
        else
            lo = mid
            f_lo = orbit_final(lo, N)
        end
    end
    return (lo + hi) / 2
end

# The smallest a > a_prev whose orbit first returns to 0 after
# exactly 2^n steps (i.e. the first zero above a_prev).
function next_parameter(n::Int, a_prev::BigFloat, a_prevprev::BigFloat)
    N = 2^n
    if n == 2
        step = BigFloat("0.001")
        max_a = BigFloat(2)
    else
        prev_gap = a_prev - a_prevprev
        step = prev_gap / 200
        max_a = a_prev + 2 * prev_gap
    end
    lo, hi = first_bracket(N, a_prev, step, max_a)
    return bisect_root(N, lo, hi)
end

function main()
    a_vals = Vector{BigFloat}(undef, 10)
    a_vals[1] = BigFloat(1)  # a(1) = 1: orbit 0, 1, 0, ...
    for n in 2:10
        a_vals[n] = next_parameter(n, a_vals[n - 1], n >= 3 ? a_vals[n - 2] : BigFloat(0))
    end

    deltas = Vector{BigFloat}(undef, 10)
    deltas[1] = BigFloat(0)
    deltas[2] = BigFloat(0)
    for n in 3:10
        deltas[n] = (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1])
    end

    # Extrapolate the limit of delta(n) from the last three values,
    # assuming delta(n) = L + c * r^n (geometric convergence).
    # r = (d10 - d9) / (d9 - d8); then L = d10 - (d10 - d9) * r / (r - 1).
    r_delta = (deltas[10] - deltas[9]) / (deltas[9] - deltas[8])
    delta_limit = deltas[10] - (deltas[10] - deltas[9]) * r_delta / (r_delta - 1)

    # Limit of a(n): the remaining tail is geometric with ratio
    # 1 / delta_limit, so limit - a10 = (a10 - a9) / (delta_limit - 1).
    limit_a = a_vals[10] + (a_vals[10] - a_vals[9]) / (delta_limit - 1)

    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            if n <= 2
                println(io, "$n,$(@sprintf("%.30f", a_vals[n])),0")
            else
                println(io, "$n,$(@sprintf("%.30f", a_vals[n])),$(@sprintf("%.15f", deltas[n]))")
            end
        end
    end

    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.15f", delta_limit)), \"limit\": $(@sprintf("%.15f", limit_a))}")
    end

    for n in 1:10
        println(n, " ", @sprintf("%.30f", a_vals[n]), " ", @sprintf("%.15f", deltas[n]))
    end
    println("delta_limit = ", @sprintf("%.15f", delta_limit))
    println("limit_a = ", @sprintf("%.15f", limit_a))
end

main()
