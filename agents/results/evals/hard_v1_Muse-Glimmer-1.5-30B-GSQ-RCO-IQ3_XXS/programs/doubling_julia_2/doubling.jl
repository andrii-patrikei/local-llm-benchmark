using Printf

setprecision(BigFloat, 256)

# Test of Julia column-major storage on a small 3 x 4 pattern:
# M[i, j] with i the row (1..3) and j the column (1..4); the
# linear (column-major) order is down the first column, then the
# second, etc.  This function only checks that indexing is row, column.
function check_matrix_order()
    M = zeros(BigFloat, 3, 4)
    for j in 1:4
        for i in 1:3
            M[i, j] = BigFloat(10 * j + i)
        end
    end
    # First column must be 11, 12, 13; second column 21, 22, 23, ...
    @assert M[1, 1] == 11 && M[2, 1] == 12 && M[3, 1] == 13
    @assert M[1, 2] == 21 && M[1, 4] == 41 && M[3, 4] == 43
    return nothing
end

# Value of x_steps(a) for the orbit x_0 = 0, x_k = 1 - a*x_{k-1}^4.
function orbit_value(a::BigFloat, steps::Int)
    x = BigFloat(0)
    for _ in 1:steps
        x = BigFloat(1) - a * x^4
    end
    return x
end

# Find the first sign change of orbit_value(., steps) when scanning
# upward from prev_a with the given step.  Returns a bracket (lo, hi).
function find_bracket(prev_a::BigFloat, step::BigFloat, steps::Int)
    lo = prev_a + step
    f_lo = orbit_value(lo, steps)
    for _ in 1:10000
        hi = lo + step
        f_hi = orbit_value(hi, steps)
        if f_hi == 0
            return (hi, hi)
        end
        if f_lo * f_hi < 0
            return (lo, hi)
        end
        lo = hi
        f_lo = f_hi
    end
    error("find_bracket: no sign change found")
end

# Bisect a bracket until the width is far below 1e-30.
function bisect_root(lo::BigFloat, hi::BigFloat, steps::Int)
    if lo == hi
        return lo
    end
    f_lo = orbit_value(lo, steps)
    for _ in 1:130
        mid = (lo + hi) / 2
        f_mid = orbit_value(mid, steps)
        if f_lo * f_mid <= 0
            hi = mid
        else
            lo = mid
            f_lo = f_mid
        end
    end
    return (lo + hi) / 2
end

# Compute a(n) for n = 1..10.  a(1) = 1.  For n >= 2, a(n) is the
# next root of x_{2^n}(a) = 0 above a(n-1); the step is a small
# fraction of the previous difference, so the scan cannot jump
# over the next root.
function compute_a_values()
    a_vals = Vector{BigFloat}(undef, 10)
    a_vals[1] = BigFloat(1)
    for n in 2:10
        steps = 2^n
        if n == 2
            step = BigFloat(1) / 40
        else
            step = (a_vals[n - 1] - a_vals[n - 2]) / 20
        end
        lo, hi = find_bracket(a_vals[n - 1], step, steps)
        a_vals[n] = bisect_root(lo, hi, steps)
    end
    return a_vals
end

# delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)) for n = 3..10.
function compute_delta_values(a_vals::Vector{BigFloat})
    deltas = Vector{BigFloat}(undef, 10)
    deltas[1] = BigFloat(0)
    deltas[2] = BigFloat(0)
    for n in 3:10
        deltas[n] = (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1])
    end
    return deltas
end

# Aitken extrapolation of the last three delta values, assuming
# delta(n) approaches its limit geometrically.
function extrapolate_delta_limit(deltas::Vector{BigFloat})
    x = deltas[8]   # delta(8)
    y = deltas[9]   # delta(9)
    z = deltas[10]  # delta(10)
    return x - (y - x)^2 / (z - 2 * y + x)
end

# Limit of a(n): a(10) plus the geometric tail d10/(D-1),
# where d10 = a(10) - a(9) and D is the extrapolated delta limit.
# The error from using D for all later deltas is far below 1e-12.
function extrapolate_limit(a_vals::Vector{BigFloat}, delta_limit::BigFloat)
    d10 = a_vals[10] - a_vals[9]
    return a_vals[10] + d10 / (delta_limit - 1)
end

function main()
    check_matrix_order()
    a_vals = compute_a_values()
    deltas = compute_delta_values(a_vals)

    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            if n <= 2
                println(io, n, ",", @sprintf("%.30f", a_vals[n]), ",0")
            else
                println(io, n, ",", @sprintf("%.30f", a_vals[n]), ",", @sprintf("%.15f", deltas[n]))
            end
        end
    end

    delta_limit = extrapolate_delta_limit(deltas)
    limit = extrapolate_limit(a_vals, delta_limit)

    open("results.json", "w") do io
        println(io, "{\"delta\": ", @sprintf("%.15f", delta_limit), ", \"limit\": ", @sprintf("%.15f", limit), "}")
    end
    return nothing
end

main()
