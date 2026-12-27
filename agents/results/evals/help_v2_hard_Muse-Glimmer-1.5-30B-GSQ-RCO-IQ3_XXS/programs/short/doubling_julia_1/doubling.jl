using Printf

# Test column-major order on a small 3 x 4 pattern before using arrays.
function test_array_order()
    # In Julia, filling a matrix literal goes down columns first when
    # constructing from a linear list; verify the explicit literal layout.
    M = [1 2 3 4; 5 6 7 8; 9 10 11 12]
    @assert size(M) == (3, 4)
    @assert M[1, 1] == 1 && M[1, 4] == 4 && M[3, 1] == 9 && M[3, 4] == 12
    @assert M[2, 3] == 7
    # Linear indexing is column by column: element 5 is row 2, column 2.
    @assert M[5] == 6 && M[2] == 5 && M[4] == 2
    return true
end

# Return x_steps for the orbit starting at x0 = 0 under f(x) = 1 - a*x^4.
function orbit_value(a::BigFloat, steps::Int)
    x = BigFloat(0)
    for _ in 1:steps
        x = 1 - a * x * x * x * x
    end
    return x
end

# Find the first root of orbit_value(a, 2^n) strictly above a_prev.
# a_prev itself is a root (the previous period-doubling value), so scan
# forward in small uniform steps and bisect the first sign change.
function find_next_root(n::Int, a_prev::BigFloat, prev_diff::BigFloat)
    steps = 1 << n
    step = n == 2 ? BigFloat("0.001") : prev_diff / BigFloat(2000)
    hi = a_prev + step
    f_hi = orbit_value(hi, steps)
    while true
        next_hi = hi + step
        f_next = orbit_value(next_hi, steps)
        if f_hi * f_next < 0
            lo = hi
            hi2 = next_hi
            f_lo = f_hi
            tol = BigFloat("1e-32")
            while hi2 - lo > tol
                mid = (lo + hi2) / 2
                f_mid = orbit_value(mid, steps)
                if f_lo * f_mid <= 0
                    hi2 = mid
                else
                    lo = mid
                    f_lo = f_mid
                end
            end
            return (lo + hi2) / 2
        end
        hi = next_hi
        f_hi = f_next
    end
end

function main()
    test_array_order()
    setprecision(BigFloat, 256)

    max_n = 15
    a = Vector{BigFloat}(undef, max_n)
    a[1] = BigFloat(1)  # x2 = 1 - a = 0
    for n in 2:max_n
        prev_diff = n == 2 ? BigFloat("0.5") : a[n - 1] - a[n - 2]
        a[n] = find_next_root(n, a[n - 1], prev_diff)
        println("n=", n, " a=", Float64(a[n]))
    end

    # delta(n) for n >= 3, using a(n-1), a(n-2), a(n).
    function delta_value(n::Int)
        return (a[n - 1] - a[n - 2]) / (a[n] - a[n - 1])
    end

    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            if n <= 2
                @printf(io, "%d,%.30f,0\n", n, a[n])
            else
                @printf(io, "%d,%.30f,%.15f\n", n, a[n], delta_value(n))
            end
        end
    end

    # Extrapolate the limits from the last computed values.
    # d15 = a15 - a14, q = d15 / d14 = 1 / delta(15).
    # Tail after a15 is approximately d15 * q / (1 - q) (geometric tail).
    d_last = a[max_n] - a[max_n - 1]
    d_prev = a[max_n - 1] - a[max_n - 2]
    q = d_last / d_prev
    limit_a = a[max_n] + d_last * q / (1 - q)
    delta_limit = delta_value(max_n)

    open("results.json", "w") do io
        @printf(io, "{\"delta\": %.15f, \"limit\": %.18f}\n",
                Float64(delta_limit), Float64(limit_a))
    end
    println("delta_limit=", Float64(delta_limit))
    println("limit=", Float64(limit_a))
end

main()
