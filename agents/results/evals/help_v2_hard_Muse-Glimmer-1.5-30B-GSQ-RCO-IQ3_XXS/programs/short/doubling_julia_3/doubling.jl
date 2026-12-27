using Printf

# Precision is high enough for 30 decimal places in a(10).
setprecision(BigFloat, 256)

# Small 3 x 4 test of column-major storage: A[i, j] is stored
# with i varying fastest.  This is only a sanity check; the
# results below use a one-dimensional array of BigFloat values.
function test_array_order()
    A = reshape(collect(1:12), 3, 4)
    @assert A[1, 1] == 1
    @assert A[2, 1] == 2
    @assert A[3, 1] == 3
    @assert A[1, 2] == 4
    @assert A[3, 4] == 12
    return nothing
end

# Return x_m for the orbit x_0 = 0, x_k = 1 - a * x_{k-1}^4.
function iterate_final(a::BigFloat, m::Int)
    x = BigFloat(0)
    for _ in 1:m
        x = 1 - a * x^4
    end
    return x
end

# The first root of iterate_final(., 2^n) above prev.  The scan
# step is gap/20, where gap is the previous difference of a values
# (or 1 for n = 2).  This is much smaller than the spacing to the
# next root, so the first sign change found is the desired root.
function find_next_root(prev::BigFloat, gap::BigFloat, m::Int)
    step = gap / 20
    a = prev + step
    fa = iterate_final(a, m)
    while true
        b = a + step
        fb = iterate_final(b, m)
        if fb == 0 || fa * fb < 0
            lo = a
            hi = b
            flo = fa
            for _ in 1:140
                mid = (lo + hi) / 2
                fm = iterate_final(mid, m)
                if fm == 0
                    lo = mid
                    hi = mid
                    break
                elseif flo * fm < 0
                    hi = mid
                else
                    lo = mid
                    flo = fm
                end
            end
            return (lo + hi) / 2
        end
        a = b
        fa = fb
        if a > BigFloat(3)
            error("no sign change found")
        end
    end
end

# One-term geometric extrapolation for a_n: if a_n = limit + C*mu^n,
# then mu = (a_n - a_{n-1}) / (a_{n-1} - a_{n-2}) and
# limit = a_n - (a_n - a_{n-1}) * mu / (mu - 1).
function triple_limit(a_prev2::BigFloat, a_prev1::BigFloat, a_n::BigFloat)
    mu = (a_n - a_prev1) / (a_prev1 - a_prev2)
    return a_n - (a_n - a_prev1) * mu / (mu - 1)
end

function main()
    test_array_order()

    a = Vector{BigFloat}(undef, 10)
    a[1] = BigFloat(1)
    a[2] = find_next_root(a[1], BigFloat(1), 4)
    for n in 3:10
        gap = a[n - 1] - a[n - 2]
        a[n] = find_next_root(a[n - 1], gap, 2^n)
    end

    delta = Vector{BigFloat}(undef, 10)
    delta[1] = BigFloat(0)
    delta[2] = BigFloat(0)
    for n in 3:10
        delta[n] = (a[n - 1] - a[n - 2]) / (a[n] - a[n - 1])
    end

    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            @printf(io, "%d,%.30f,%.15f\n", n, a[n], delta[n])
        end
    end

    # Limits by extrapolation from the last values.
    # mu_n = 1/delta_n.  Extrapolate mu_n geometrically from its
    # last three values, then delta_limit = 1/mu_limit.
    mu9 = (a[9] - a[8]) / (a[8] - a[7])
    mu10 = (a[10] - a[9]) / (a[9] - a[8])
    mu8 = (a[8] - a[7]) / (a[7] - a[6])
    s_mu = (mu10 - mu9) / (mu9 - mu8)
    mu_limit = mu10 + (mu10 - mu9) * s_mu / (1 - s_mu)
    delta_limit = 1 / mu_limit

    astar8 = triple_limit(a[6], a[7], a[8])
    astar9 = triple_limit(a[7], a[8], a[9])
    astar10 = triple_limit(a[8], a[9], a[10])
    s_ast = (astar10 - astar9) / (astar9 - astar8)
    limit = astar10 + (astar10 - astar9) * s_ast / (1 - s_ast)

    open("results.json", "w") do io
        @printf(io, "{\"delta\": %.10f, \"limit\": %.15f}\n",
                Float64(delta_limit), Float64(limit))
    end
    return nothing
end

main()
