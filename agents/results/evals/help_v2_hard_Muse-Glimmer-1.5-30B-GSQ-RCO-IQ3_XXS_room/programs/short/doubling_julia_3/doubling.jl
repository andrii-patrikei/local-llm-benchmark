using Printf

# Test the column-major (column by column) order of Julia arrays on a
# small 3 x 4 pattern before using any array indexing.
function check_array_order()
    M = reshape(collect(1:12), 3, 4)   # first column: 1,2,3; second: 4,5,6; ...
    @assert M[1, 1] == 1
    @assert M[2, 1] == 2
    @assert M[3, 1] == 3
    @assert M[1, 2] == 4
    @assert M[2, 3] == 8
    @assert M[3, 4] == 12
    # Row-major traversal of the same stored matrix:
    expected = [1 4 7 10
                2 5 8 11
                3 6 9 12]
    @assert M == expected
    return true
end

# Value x_N(a) for x_0 = 0 and x_k = 1 - a * x_{k-1}^4.
function orbit_value(a::BigFloat, N::Int)
    x = zero(BigFloat)
    for _ in 1:N
        x = 1 - a * x^4
    end
    return x
end

# Bisect a sign-changing bracket [lo, hi] for orbit_value(., N).
function bisect_root(N::Int, lo::BigFloat, hi::BigFloat, flo::BigFloat)
    tol = BigFloat("1e-32")
    while hi - lo > tol
        mid = (lo + hi) / 2
        fm = orbit_value(mid, N)
        if flo * fm <= 0
            hi = mid
        else
            lo = mid
            flo = fm
        end
    end
    return (lo + hi) / 2
end

# Smallest a > prev whose orbit first returns to 0 after exactly 2^n steps.
# Such an a is a root of orbit_value(., 2^n); earlier roots correspond to
# smaller powers of two, so scanning from just above prev and taking the
# first sign change gives the new one.  The scan step is far below the
# expected spacing (prev_diff / delta, with delta about 7.3), so no
# root is skipped.
function find_next_a(n::Int, prev::BigFloat, prev_diff::BigFloat)
    N = 2^n
    step = n == 1 ? BigFloat("0.01") : prev_diff / BigFloat(200)
    a = prev + step
    fa = orbit_value(a, N)
    while true
        a_next = a + step
        fa_next = orbit_value(a_next, N)
        if fa * fa_next < 0
            return bisect_root(N, a, a_next, fa)
        end
        a = a_next
        fa = fa_next
    end
end

# Compute a(1), ..., a(m) in increasing order.
function compute_as(m::Int)
    as = Vector{BigFloat}(undef, m)
    prev = zero(BigFloat)
    prev_diff = BigFloat(1)          # a(1) - 0
    for n in 1:m
        a_n = find_next_a(n, prev, prev_diff)
        as[n] = a_n
        prev_diff = a_n - prev
        prev = a_n
    end
    return as
end

# delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)) for n >= 3.
function delta_value(as, n::Int)
    return (as[n - 1] - as[n - 2]) / (as[n] - as[n - 1])
end

# Extrapolate the limits from a(10), a(11), a(12).
# delta(n) approaches its limit geometrically, so Aitken's formula on
# the last three deltas estimates the limit and the ratio r of the
# successive errors.  The tail of a(n) is then summed using the
# extrapolated future deltas.
function extrapolate_limits(as)
    d10 = delta_value(as, 10)
    d11 = delta_value(as, 11)
    d12 = delta_value(as, 12)
    denom = d12 - 2 * d11 + d10
    delta_limit = d12 - (d12 - d11)^2 / denom
    r = (d12 - d11) / (d11 - d10)
    # Future deltas: delta_{k+1} = delta_limit + r * (delta_k - delta_limit)
    d_next = d12
    limit = as[12]
    d_prev = as[12] - as[11]
    for _ in 1:50
        d_next = delta_limit + r * (d_next - delta_limit)
        d_prev = d_prev / d_next
        limit += d_prev
        if d_prev < BigFloat("1e-18")
            break
        end
    end
    return delta_limit, limit
end

function main()
    check_array_order()
    setprecision(BigFloat, 256)
    as = compute_as(12)

    # steps.csv: n = 1..10, a with 30 decimal places.
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            if n <= 2
                @printf(io, "%d,%.30f,0\n", n, as[n])
            else
                @printf(io, "%d,%.30f,%.15f\n", n, as[n], delta_value(as, n))
            end
        end
    end

    delta_limit, limit = extrapolate_limits(as)
    open("results.json", "w") do io
        @printf(io, "{\"delta\": %.10f, \"limit\": %.15f}\n", delta_limit, limit)
    end
    for n in 1:12
        println("residual n=", n, "  ", orbit_value(as[n], 2^n))
    end
    println("a(10) = ", as[10])
    println("delta limit = ", delta_limit)
    println("a limit = ", limit)
end

main()
