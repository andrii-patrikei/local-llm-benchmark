using Printf

# Test the column-major order of a 3 x 4 array on a small pattern.
function test_array_order()
    # Build the matrix column by column: first column 1,2,3; second 4,5,6, etc.
    A = zeros(Int, 3, 4)
    for col in 1:4
        for row in 1:3
            A[row, col] = 3 * (col - 1) + row
        end
    end
    # Column-major storage means A[1,1]=1, A[2,1]=2, A[3,1]=3, A[1,2]=4, ...
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    return A
end

# Value of x_{2^n}(a) for the orbit starting at x0 = 0.
function orbit_value(a::BigFloat, steps::Int)
    x = BigFloat(0)
    for _ in 1:steps
        x = 1 - a * x^4
    end
    return x
end

# Smallest root of orbit_value(., 2^n) strictly above a_prev.
# a_prev itself is a root (the previous period-doubling value). The
# orbit function oscillates on a scale much smaller than the gap to
# the next root, so a doubling search can jump over a sign-change
# interval. Instead scan sequentially with a step of prevdiff/1000
# (prevdiff is the previous gap) until the first sign change, then
# bisect to a width below 1e-30.
function next_root(n::Int, a_prev::BigFloat, prevdiff::BigFloat)
    steps = 1 << n
    step = prevdiff * BigFloat("0.001")
    low = a_prev + step
    flow = orbit_value(low, steps)
    high = low
    fh = flow
    while true
        high += step
        fh = orbit_value(high, steps)
        if flow * fh < 0
            break
        end
        if high - a_prev > BigFloat(10) * prevdiff
            error("no sign change found for n = $n")
        end
    end
    tol = BigFloat("1e-30")
    while high - low > tol
        mid = (low + high) / 2
        fm = orbit_value(mid, steps)
        if flow * fm < 0
            high = mid
            fh = fm
        else
            low = mid
            flow = fm
        end
    end
    return (low + high) / 2
end

function main()
    setprecision(BigFloat, 256)
    test_array_order()

    # Compute a(1) .. a(13); the extra values are used only to extrapolate
    # the two limits more accurately.
    a = Vector{BigFloat}(undef, 13)
    a[1] = BigFloat(1)
    for n in 2:13
        prevdiff = n == 2 ? BigFloat(1) : a[n - 1] - a[n - 2]
        a[n] = next_root(n, a[n - 1], prevdiff)
        println("a($n) = ", @sprintf("%.30f", a[n]))
    end

    deltas = Vector{BigFloat}(undef, 13)
    for n in 3:13
        deltas[n] = (a[n - 1] - a[n - 2]) / (a[n] - a[n - 1])
    end
    for n in 3:13
        println("delta($n) = ", @sprintf("%.12f", deltas[n]))
    end

    # Extrapolate delta limit from the last three deltas, assuming the
    # differences delta(n)-delta(n-1) shrink geometrically.
    q = (deltas[13] - deltas[12]) / (deltas[12] - deltas[11])
    delta_limit = deltas[13] + (deltas[13] - deltas[12]) * q / (1 - q)
    # Tail of the a sequence: d_{13} * (1/delta + 1/delta^2 + ...) with
    # d_{13} = (a13 - a12) / delta, i.e. (a13-a12)/(delta_limit - 1).
    limit = a[13] + (a[13] - a[12]) / (delta_limit - 1)

    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            d = n <= 2 ? BigFloat(0) : deltas[n]
            println(io, "$n,", @sprintf("%.30f", a[n]), ",", @sprintf("%.15f", d))
        end
    end

    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.12f", delta_limit)), \"limit\": $(@sprintf("%.15f", limit))}")
    end
    println("delta_limit = ", @sprintf("%.12f", delta_limit))
    println("limit = ", @sprintf("%.15f", limit))
end

main()
