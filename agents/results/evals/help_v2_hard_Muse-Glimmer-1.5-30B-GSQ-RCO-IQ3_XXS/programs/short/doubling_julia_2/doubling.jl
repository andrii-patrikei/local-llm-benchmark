using Printf

# High precision is essential: a(10) must be correct to 1e-25.
setprecision(BigFloat, 256)

# Julia stores arrays column by column.  Test this on a 3 x 4 pattern:
# linear indices run down the first column, then the second, and so on.
function test_column_order()
    M = Matrix{Int}(undef, 3, 4)
    for j in 1:4, i in 1:3
        M[i, j] = (j - 1) * 3 + i
    end
    @assert M[1, 1] == 1 && M[2, 1] == 2 && M[3, 1] == 3 && M[1, 2] == 4
    @assert M[1] == 1 && M[2] == 2 && M[3] == 3 && M[4] == 4 && M[12] == 12
    @assert M[3, 4] == 12
    return true
end

# x(k) for the map f(x) = 1 - a*x^4, starting from x0 = 0.
function iterate_value(a::BigFloat, k::Int)
    x = BigFloat(0)
    for _ in 1:k
        x = 1 - a * x^4
    end
    return x
end

# Verify that a is a first return at step k: x(k) = 0 (to working
# precision) and no earlier positive step is zero.
function check_first_return(a::BigFloat, k::Int)
    x = BigFloat(0)
    for step in 1:k
        x = 1 - a * x^4
        if step < k
            @assert abs(x) > BigFloat("1e-12")
        end
    end
    @assert abs(x) < BigFloat("1e-40")
    return true
end

# Bisection for a sign-change bracket of iterate_value(a, k).
function bisect_root(k::Int, lo::BigFloat, hi::BigFloat)
    flo = iterate_value(lo, k)
    @assert flo * iterate_value(hi, k) < 0
    for _ in 1:150
        mid = (lo + hi) / 2
        fm = iterate_value(mid, k)
        if flo * fm < 0
            hi = mid
        else
            lo = mid
            flo = fm
        end
    end
    return (lo + hi) / 2
end

# The next a(n): scan upward from a(n-1) with a step much smaller than
# the previous increment, so the first sign change found is the first
# new root (the earlier root at a(n-1) itself is not used as a bracket end).
function find_next_a(n::Int, prev::BigFloat, prevprev::BigFloat)
    k = 2^n
    h = n == 2 ? BigFloat("0.001") : (prev - prevprev) / 1000
    xprev = prev + h
    vprev = iterate_value(xprev, k)
    x = xprev
    while true
        x = xprev + h
        v = iterate_value(x, k)
        if vprev * v < 0
            return bisect_root(k, xprev, x)
        end
        xprev = x
        vprev = v
        @assert x < prev + 1
    end
end

test_column_order()

# a(1) = 1 exactly: x(2) = 1 - a = 0.
a_vals = BigFloat[BigFloat(1)]
for n in 2:10
    val = find_next_a(n, a_vals[end], length(a_vals) >= 2 ? a_vals[end - 1] : BigFloat(0))
    check_first_return(val, 2^n)
    push!(a_vals, val)
end

# delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)) for n >= 3.
delta_vals = BigFloat[]
for n in 1:10
    if n < 3
        push!(delta_vals, BigFloat(0))
    else
        push!(delta_vals, (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1]))
    end
end

# Limit of delta: extrapolate the last three deltas assuming their
# successive differences decay geometrically.
e1 = delta_vals[10] - delta_vals[9]
e2 = delta_vals[9] - delta_vals[8]
q = e1 / e2
delta_limit = delta_vals[10] + e1 * q / (1 - q)

# Limit of a: with increments eventually geometric with ratio 1/delta_limit,
# the tail after a(10) is d10 / (delta_limit - 1), where d10 = a(10) - a(9).
a_limit = a_vals[10] + (a_vals[10] - a_vals[9]) / (delta_limit - 1)

open("steps.csv", "w") do io
    println(io, "n,a,delta")
    for n in 1:10
        if n < 3
            println(io, string(n, ",", @sprintf("%.30f", a_vals[n]), ",0"))
        else
            println(io, string(n, ",", @sprintf("%.30f", a_vals[n]), ",",
                             @sprintf("%.30f", delta_vals[n])))
        end
    end
end

open("results.json", "w") do io
    println(io, string("{\"delta\": ", @sprintf("%.15f", delta_limit),
                       ", \"limit\": ", @sprintf("%.15f", a_limit), "}"))
end
