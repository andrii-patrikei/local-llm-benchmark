using Printf

# Value of the orbit after N steps starting from x0 = 0 for f(x) = 1 - a*x^4.
function orbit_value(a::BigFloat, N::Int)
    x = BigFloat(0)
    for _ in 1:N
        x2 = x * x
        x4 = x2 * x2
        x = 1 - a * x4
    end
    return x
end

# Bisection on a bracket [lo, hi] where orbit_value changes sign.
function bisect_root(N::Int, lo::BigFloat, hi::BigFloat, flo::BigFloat, tol::BigFloat)
    while hi - lo > tol
        mid = (lo + hi) / 2
        fm = orbit_value(mid, N)
        if fm == 0
            return mid
        elseif sign(fm) == sign(flo)
            lo = mid
            flo = fm
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

# First root of orbit_value(., N) above a_prev, found by scanning upward
# in steps of `step` and then bisecting the first sign-change bracket.
function find_next_root(N::Int, a_prev::BigFloat, step::BigFloat, tol::BigFloat)
    prev = a_prev + step / 10
    prev_f = orbit_value(prev, N)
    for i in 1:1000
        a = a_prev + i * step
        fa = orbit_value(a, N)
        if fa == 0
            return a
        elseif sign(fa) != sign(prev_f)
            return bisect_root(N, prev, a, prev_f, tol)
        end
        prev = a
        prev_f = fa
    end
    error("no sign-change bracket found")
end

# a(n) for n = 1..max_n. a(1) = 1. For n >= 3 the step used for the
# scan is (a(n-1) - a(n-2)) / 64, well below the expected next
# difference (a(n) - a(n-1)) ~ (a(n-1) - a(n-2)) / 7.28.
function compute_a_values(max_n::Int, tol::BigFloat)
    a_vals = Vector{BigFloat}()
    push!(a_vals, BigFloat(1))
    if max_n >= 2
        push!(a_vals, find_next_root(4, BigFloat(1), BigFloat("0.05"), tol))
    end
    for n in 3:max_n
        N = 1 << n
        diff_prev = a_vals[n - 1] - a_vals[n - 2]
        step = diff_prev / 64
        push!(a_vals, find_next_root(N, a_vals[n - 1], step, tol))
    end
    return a_vals
end

# delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)) for n >= 3;
# 0 for n = 1 and n = 2.
function compute_deltas(a_vals::Vector{BigFloat})
    deltas = Vector{BigFloat}(undef, length(a_vals))
    deltas[1] = BigFloat(0)
    if length(a_vals) >= 2
        deltas[2] = BigFloat(0)
    end
    for n in 3:length(a_vals)
        deltas[n] = (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1])
    end
    return deltas
end

# Limits, extrapolated from the last computed values.
# The a-limit uses the geometric tail a(m) + (a(m)-a(m-1)) / (delta(m)-1).
# The delta-limit assumes the last two differences delta(m)-delta(m-1)
# and delta(m-1)-delta(m-2) form a geometric sequence.
function extrapolate_limits(a_vals::Vector{BigFloat}, deltas::Vector{BigFloat})
    m = length(a_vals)
    d_last = a_vals[m] - a_vals[m - 1]
    limit_a = a_vals[m] + d_last / (deltas[m] - 1)
    e_prev = deltas[m - 1] - deltas[m - 2]
    e_last = deltas[m] - deltas[m - 1]
    r = e_last / e_prev
    delta_limit = deltas[m] + e_last * r / (1 - r)
    return delta_limit, limit_a
end

# Check the column-major order of a 3 x 4 array: the first column is
# 1, 2, 3, the second column is 4, 5, 6, and so on.
function test_array_order()
    A = reshape(collect(1:12), 3, 4)
    if !(A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3 &&
         A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6 &&
         A[1, 4] == 10 && A[3, 4] == 12)
        error("array order test failed")
    end
    return true
end

function write_steps_csv(a_vals::Vector{BigFloat}, deltas::Vector{BigFloat})
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            a_str = @sprintf("%.30f", a_vals[n])
            delta_str = n <= 2 ? "0" : @sprintf("%.15f", deltas[n])
            println(io, "$n,$a_str,$delta_str")
        end
    end
end

function write_results_json(delta_limit::BigFloat, limit_a::BigFloat)
    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.15f", delta_limit)), \"limit\": $(@sprintf("%.15f", limit_a))}")
    end
end

function main()
    setprecision(BigFloat, 256)
    test_array_order()
    tol = BigFloat("1e-30")
    # a(1)..a(10) are written to steps.csv; a(11)..a(16) are computed
    # only to extrapolate the two limits accurately.
    a_vals = compute_a_values(16, tol)
    deltas = compute_deltas(a_vals)
    delta_limit, limit_a = extrapolate_limits(a_vals, deltas)
    write_steps_csv(a_vals, deltas)
    write_results_json(delta_limit, limit_a)
end

main()
