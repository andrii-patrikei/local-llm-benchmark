using Printf

setprecision(BigFloat, 256)

# Orbit of 0 under f(x) = 1 - a*x^4, iterated k times.
function orbit_x(a::BigFloat, k::Int)
    x = BigFloat(0)
    for i in 1:k
        x = 1 - a * x^4
    end
    return x
end

# Bisection on a bracket [a_lo, a_hi] where orbit_x changes sign.
function bisect_root(a_lo::BigFloat, a_hi::BigFloat, p::Int, tol::BigFloat)
    flo = orbit_x(a_lo, p)
    for _ in 1:300
        if a_hi - a_lo <= tol
            break
        end
        mid = (a_lo + a_hi) / 2
        fm = orbit_x(mid, p)
        if fm == 0
            return mid
        elseif flo * fm < 0
            a_hi = mid
        else
            a_lo = mid
            flo = fm
        end
    end
    return (a_lo + a_hi) / 2
end

# Smallest a > a_prev whose first return to 0 is after exactly 2^n steps.
# The first sample after a_prev is taken unconditionally, then the first
# sign change of x_{2^n}(a) brackets the new root; earlier roots are
# avoided by starting above a_prev.
function find_next(a_prev::BigFloat, a_prev2::BigFloat, n::Int)
    p = 2^n
    tol = BigFloat("1e-32")
    step = (n == 2) ? BigFloat("0.01") : (a_prev - a_prev2) / BigFloat(100)
    a_cur = a_prev + step
    x_cur = orbit_x(a_cur, p)
    for _ in 1:10000
        a_next = a_cur + step
        x_next = orbit_x(a_next, p)
        if x_cur * x_next < 0
            return bisect_root(a_cur, a_next, p, tol)
        end
        a_cur = a_next
        x_cur = x_next
    end
    error("no sign change found for n = $n")
end

function compute_a_values()
    a_vals = Vector{BigFloat}(undef, 10)
    a_vals[1] = BigFloat(1)
    a_vals[2] = find_next(a_vals[1], BigFloat(0), 2)
    for n in 3:10
        a_vals[n] = find_next(a_vals[n - 1], a_vals[n - 2], n)
    end
    return a_vals
end

# delta[n] for n = 3..10; entries 1 and 2 are unused (written as 0).
function compute_deltas(a_vals::Vector{BigFloat})
    deltas = Vector{BigFloat}(undef, 11)
    for n in 3:10
        deltas[n] = (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1])
    end
    return deltas
end

# Extrapolate both limits.  Fit the last three deltas to
# delta(n) = L + A*q^n, then continue the tail of the a-sequence
# with the fitted deltas.
function extrapolate_limits(a_vals::Vector{BigFloat}, deltas::Vector{BigFloat})
    q = (deltas[10] - deltas[9]) / (deltas[9] - deltas[8])
    A = (deltas[10] - deltas[9]) / (q^9 * (q - 1))
    delta_limit = deltas[9] - A * q^9
    d = a_vals[10] - a_vals[9]
    a_limit = a_vals[10]
    for k in 11:100
        delta_k = delta_limit + A * q^k
        d = d / delta_k
        a_limit += d
        if abs(d) < BigFloat("1e-35")
            break
        end
    end
    return delta_limit, a_limit
end

function write_steps_csv(a_vals::Vector{BigFloat}, deltas::Vector{BigFloat})
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            a_str = @sprintf("%.30f", a_vals[n])
            d_str = (n <= 2) ? "0" : @sprintf("%.20f", deltas[n])
            println(io, "$n,$a_str,$d_str")
        end
    end
end

function write_results_json(delta_limit::BigFloat, a_limit::BigFloat)
    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.20f", delta_limit)), \"limit\": $(@sprintf("%.20f", a_limit))}")
    end
end

# Check the 3 x 4 column-major storage order on a small pattern:
# A[i, j] must be read by row i and column j, while linear order
# goes down the first column, then the second, and so on.
function test_small_matrix_3x4()
    A = Matrix{Int}(undef, 3, 4)
    for j in 1:4
        for i in 1:3
            A[i, j] = (j - 1) * 3 + i
        end
    end
    @assert A[1, 1] == 1
    @assert A[2, 1] == 2
    @assert A[1, 2] == 4
    @assert A[3, 4] == 12
    @assert A[2, 3] == 8
    linear = vec(A)
    for idx in 1:12
        @assert linear[idx] == idx
    end
    return true
end

function main()
    test_small_matrix_3x4()
    a_vals = compute_a_values()
    deltas = compute_deltas(a_vals)
    delta_limit, a_limit = extrapolate_limits(a_vals, deltas)
    write_steps_csv(a_vals, deltas)
    write_results_json(delta_limit, a_limit)
end

main()
