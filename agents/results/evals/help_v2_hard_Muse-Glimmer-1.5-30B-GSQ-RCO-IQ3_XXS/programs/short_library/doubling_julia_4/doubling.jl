using Printf

setprecision(BigFloat, 256)

# Test the column-major order of Julia arrays on a small 3 x 4 pattern.
# In Julia, A[i, j] is stored with i varying first (column by column):
# the linear indices 1,2,3 are (1,1), (2,1), (3,1) and 4 is (1,2).
function test_array_order()
    A = zeros(Float64, 3, 4)
    for j in 1:4
        for i in 1:3
            A[i, j] = 10 * i + j
        end
    end
    @assert A[1, 1] == 11
    @assert A[2, 3] == 23
    @assert A[3, 4] == 34
    @assert A[1] == 11 && A[2] == 21 && A[3] == 31 && A[4] == 12
    @assert A[12] == 34
    return true
end

# One iterate of f(x) = 1 - a * x^4.
function iterate_once(a::BigFloat, x::BigFloat)
    return 1 - a * (x * x * x * x)
end

# x_m(a) starting from x_0 = 0 after m steps.
function orbit_value(a::BigFloat, m::Int)
    x = BigFloat(0)
    for _ in 1:m
        x = iterate_once(a, x)
    end
    return x
end

# Find the first root of orbit_value(a, m) strictly after `prev`,
# scanning forward with `step`, then bisecting the sign-change bracket.
function find_next_root(prev::BigFloat, step::BigFloat, m::Int)
    lo = prev + step
    flo = orbit_value(lo, m)
    for k in 2:100
        hi = prev + k * step
        fhi = orbit_value(hi, m)
        if flo == 0
            return lo
        end
        if sign(flo) != sign(fhi)
            for _ in 1:110
                mid = (lo + hi) / 2
                fm = orbit_value(mid, m)
                if fm == 0
                    lo = hi = mid
                    break
                elseif sign(fm) == sign(flo)
                    lo = mid
                    flo = fm
                else
                    hi = mid
                end
            end
            return (lo + hi) / 2
        end
        lo = hi
        flo = fhi
    end
    error("no sign-change bracket found for m = $m")
end

# Check that `a` gives a first return to 0 after exactly 2^n steps.
function first_return_ok(a::BigFloat, n::Int)
    tol = BigFloat("1e-30")
    for k in 1:(n - 1)
        if abs(orbit_value(a, 1 << k)) <= tol
            return false
        end
    end
    return abs(orbit_value(a, 1 << n)) <= tol
end

function compute_a_values(max_n::Int)
    test_array_order()
    a_values = BigFloat[BigFloat(1)]  # a(1) = 1
    for n in 2:max_n
        m = 1 << n
        step = n == 2 ? BigFloat("0.01") : (a_values[end] - a_values[end - 1]) / 8
        an = find_next_root(a_values[end], step, m)
        @assert first_return_ok(an, n)
        push!(a_values, an)
    end
    return a_values
end

function delta_value(a_values::Vector{BigFloat}, n::Int)
    return (a_values[n - 1] - a_values[n - 2]) / (a_values[n] - a_values[n - 1])
end

function main()
    # a(1)..a(10) are written to steps.csv. Computing further values
    # (up to n = 17) improves the extrapolated limits in results.json.
    a_values = compute_a_values(17)

    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            if n <= 2
                println(io, "$n,$(@sprintf("%.30f", a_values[n])),0")
            else
                println(io, "$n,$(@sprintf("%.30f", a_values[n])),$(@sprintf("%.20f", delta_value(a_values, n)))")
            end
        end
    end

    # Limit of a(n): geometric tail estimate from the last two values,
    # using delta(17) for the ratio of successive differences.
    d_last = delta_value(a_values, 17)
    limit_a = a_values[17] + (a_values[17] - a_values[16]) / (d_last - 1)

    # Limit of delta(n): extrapolate the last three deltas assuming
    # successive differences decay geometrically.
    d15 = delta_value(a_values, 15)
    d16 = delta_value(a_values, 16)
    d17 = d_last
    r = (d17 - d16) / (d16 - d15)
    limit_delta = d17 + (d17 - d16) * r / (1 - r)

    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.12f", limit_delta)), \"limit\": $(@sprintf("%.15f", limit_a))}")
    end
end

main()
