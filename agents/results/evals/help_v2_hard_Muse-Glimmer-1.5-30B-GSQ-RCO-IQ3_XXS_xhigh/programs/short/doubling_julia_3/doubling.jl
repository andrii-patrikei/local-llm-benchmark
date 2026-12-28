using Printf

setprecision(BigFloat, 200)

# Test the column-major order of a 3 x 4 array.
# In Julia A[r, c] is indexed row first, but the storage order
# goes down the first column, then the second column, and so on.
function check_array_order()
    A = [1 2 3 4; 5 6 7 8; 9 10 11 12]
    for r in 1:3
        for c in 1:4
            if A[r, c] != (r - 1) * 4 + c
                return false
            end
        end
    end
    for k in 1:12
        col = div(k - 1, 3) + 1
        row = mod(k - 1, 3) + 1
        if A[k] != (row - 1) * 4 + col
            return false
        end
    end
    return true
end

# Iterate f(x) = 1 - a * x^4 starting from x0 = 0.
function iterate_map(a::BigFloat, steps::Int)
    x = big(0.0)
    for _ in 1:steps
        x2 = x * x
        x4 = x2 * x2
        x = 1 - a * x4
    end
    return x
end

# The value x_{2^n} for the orbit starting at 0.
function return_value(a::BigFloat, n::Int)
    return iterate_map(a, 1 << n)
end

# Bisect a bracket [lo, hi] on which return_value changes sign.
function bisect_root(lo::BigFloat, hi::BigFloat, flo::BigFloat, n::Int, tol::BigFloat)
    while hi - lo > tol
        mid = (lo + hi) / 2
        fm = return_value(mid, n)
        if fm == 0
            return mid
        elseif flo * fm < 0
            hi = mid
        else
            lo = mid
            flo = fm
        end
    end
    return (lo + hi) / 2
end

# Find the first root of return_value(., n) above a_prev.
# The step is one hundredth of the previous difference, so the
# scan steps over the interval to the next root one small step
# at a time and cannot jump over a pair of roots.
function find_next_root(a_prev::BigFloat, diff_prev::BigFloat, n::Int, tol::BigFloat)
    step = diff_prev / 100
    prev_a = a_prev + step
    prev_v = return_value(prev_a, n)
    if prev_v == 0
        return prev_a
    end
    for _ in 1:10000
        a_cur = prev_a + step
        v_cur = return_value(a_cur, n)
        if v_cur == 0
            return a_cur
        end
        if prev_v * v_cur < 0
            return bisect_root(prev_a, a_cur, prev_v, n, tol)
        end
        prev_a = a_cur
        prev_v = v_cur
    end
    error("no bracket found for n = $n")
end

# Compute a(1), ..., a(max_n). a_vals[k] is a(k).
function compute_sequence(max_n::Int)
    a_vals = BigFloat[]
    push!(a_vals, big(1.0))
    for n in 2:max_n
        diff_prev = n == 2 ? big(0.5) : a_vals[end] - a_vals[end - 1]
        tol = n <= 10 ? big(1e-32) : diff_prev * big(1e-12)
        an = find_next_root(a_vals[end], diff_prev, n, tol)
        push!(a_vals, an)
    end
    return a_vals
end

# delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)), for n >= 3.
function delta_from_sequence(a_vals::Vector{BigFloat}, n::Int)
    return (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1])
end

# Extrapolate the limits from the last computed term.
# The differences decrease by a factor close to delta, so the
# tail after the last term is d_last / (delta_last - 1) when
# delta is treated as constant from now on. With the last
# term at n = 18 this tail is below 1e-14 and the change
# of delta in the tail changes the result by far less.
function extrapolate_limits(a_vals::Vector{BigFloat})
    m = length(a_vals)
    d_last = a_vals[m] - a_vals[m - 1]
    delta_last = (a_vals[m - 1] - a_vals[m - 2]) / d_last
    limit = a_vals[m] + d_last / (delta_last - 1)
    return delta_last, limit
end

function write_steps_csv(a_vals::Vector{BigFloat})
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            a_str = @sprintf("%.30f", a_vals[n])
            if n <= 2
                println(io, "$n,$a_str,0")
            else
                d_str = @sprintf("%.20f", delta_from_sequence(a_vals, n))
                println(io, "$n,$a_str,$d_str")
            end
        end
    end
end

function write_results_json(delta_limit::BigFloat, limit::BigFloat)
    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.15f", delta_limit)), \"limit\": $(@sprintf("%.18f", limit))}")
    end
end

function main()
    if !check_array_order()
        error("array order check failed")
    end
    a_vals = compute_sequence(18)
    write_steps_csv(a_vals)
    delta_limit, limit = extrapolate_limits(a_vals)
    write_results_json(delta_limit, limit)
end

main()
