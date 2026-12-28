setprecision(BigFloat, 256)

# Test the row / column order on a small 3 x 4 pattern.
# Julia stores arrays column by column: A[1,1], A[2,1], A[3,1] come
# first, then A[1,2], A[2,2], A[3,2], and so on.
function check_array_order()
    A = zeros(Int, 3, 4)
    for col in 1:4
        for row in 1:3
            A[row, col] = (col - 1) * 3 + row
        end
    end
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    @assert A[2] == 2 && A[4] == 4
    return true
end

# x_0 = 0, x_k = 1 - a * x_{k-1}^4.  Return x_steps.
function orbit_value(a::BigFloat, steps::Int)::BigFloat
    x = BigFloat(0)
    for _ in 1:steps
        x2 = x * x
        x = BigFloat(1) - a * (x2 * x2)
    end
    return x
end

# The smallest root of orbit_value(a, 2^n) = 0 strictly above a_prev.
# The function has one smooth hump between successive superstable
# parameters, so a scan with step d_prev/500 (d_prev is the previous
# spacing, about 7.3 times the next spacing) finds the first sign
# change, and bisection then refines that bracket to 1e-30.
function find_first_root(n::Int, a_prev::BigFloat, d_prev::BigFloat)::BigFloat
    steps = 1 << n
    if n == 2
        step = BigFloat(1) / BigFloat(1000)
        hi_limit = BigFloat(2)
    else
        step = d_prev / BigFloat(500)
        hi_limit = a_prev + d_prev
    end
    prev_a = a_prev + step
    prev_v = orbit_value(prev_a, steps)
    if prev_v == 0
        return prev_a
    end
    a = prev_a + step
    bracket_left = BigFloat(0)
    bracket_right = BigFloat(0)
    bracket_fl = BigFloat(0)
    found = false
    while a <= hi_limit
        v = orbit_value(a, steps)
        if v == 0
            return a
        end
        if prev_v * v < 0
            bracket_left = prev_a
            bracket_right = a
            bracket_fl = prev_v
            found = true
            break
        end
        prev_a = a
        prev_v = v
        a += step
    end
    if !found
        error("no sign change found for n = $n")
    end
    l = bracket_left
    r = bracket_right
    fl = bracket_fl
    tol = BigFloat("1e-30")
    while r - l > tol
        m = (l + r) / 2
        fm = orbit_value(m, steps)
        if fl * fm <= 0
            r = m
        else
            l = m
            fl = fm
        end
    end
    return (l + r) / 2
end

# a(1) = 1, then a(2), a(3), ... up to n_max.
function compute_a_sequence(n_max::Int)::Vector{BigFloat}
    a_vals = BigFloat[]
    push!(a_vals, BigFloat(1))
    for n in 2:n_max
        if n == 2
            push!(a_vals, find_first_root(n, a_vals[end], BigFloat(1)))
        else
            d_prev = a_vals[end] - a_vals[end - 1]
            push!(a_vals, find_first_root(n, a_vals[end], d_prev))
        end
    end
    return a_vals
end

# deltas[n] = (a(n-1) - a(n-2)) / (a(n) - a(n-1)) for n >= 3;
# deltas[1] and deltas[2] are left as 0.
function compute_deltas(a_vals::Vector{BigFloat})::Vector{BigFloat}
    deltas = zeros(BigFloat, length(a_vals) + 1)
    for n in 3:length(a_vals)
        deltas[n] = (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1])
    end
    return deltas
end

# Format a BigFloat with a fixed number of digits after the decimal point.
function format_fixed(x::BigFloat, digits::Int)::String
    scale = BigFloat(10)^digits
    q = round(BigInt, x * scale)
    sign = q < 0 ? "-" : ""
    s = string(abs(q))
    if length(s) <= digits
        s = string(repeat('0', digits + 1 - length(s))) * s
    end
    integer_part = s[1:(end - digits)]
    fractional_part = s[(end - digits + 1):end]
    return sign * integer_part * "." * fractional_part
end

# Write steps.csv for n = 1 to 10.
function write_steps_csv(a_vals::Vector{BigFloat}, deltas::Vector{BigFloat})
    open("steps.csv", "w") do io
        write(io, "n,a,delta\n")
        for n in 1:10
            a_text = format_fixed(a_vals[n], 30)
            delta_text = n <= 2 ? "0" : format_fixed(deltas[n], 15)
            write(io, string(n, ",", a_text, ",", delta_text, "\n"))
        end
    end
    return nothing
end

# Estimate the two limits from the last computed values.
# The differences delta_n - delta_{n-1} decay geometrically with
# ratio r estimated from the last two differences, giving
# delta_limit = delta_N + e_N * r / (1 - r).
# Then, with d_N = a_N - a_{N-1}, the geometric tail gives
# limit = a_N + d_N / (delta_limit - 1).
function estimate_limits(a_vals::Vector{BigFloat}, deltas::Vector{BigFloat})
    N = length(a_vals)
    delta_N = deltas[N]
    e_N = deltas[N] - deltas[N - 1]
    e_prev = deltas[N - 1] - deltas[N - 2]
    r = e_N / e_prev
    delta_limit = delta_N + e_N * r / (BigFloat(1) - r)
    d_N = a_vals[N] - a_vals[N - 1]
    limit = a_vals[N] + d_N / (delta_limit - BigFloat(1))
    return delta_limit, limit
end

# Write results.json with the two limits.
function write_results_json(delta_limit::BigFloat, limit::BigFloat)
    open("results.json", "w") do io
        write(io, string("{", "\"delta\": ", format_fixed(delta_limit, 15),
            ", \"limit\": ", format_fixed(limit, 18), "}\n"))
    end
    return nothing
end

function main()
    check_array_order()
    a_vals = compute_a_sequence(18)
    deltas = compute_deltas(a_vals)
    write_steps_csv(a_vals, deltas)
    delta_limit, limit = estimate_limits(a_vals, deltas)
    write_results_json(delta_limit, limit)
    println("delta limit = ", format_fixed(delta_limit, 15))
    println("limit = ", format_fixed(limit, 18))
    return nothing
end

main()
