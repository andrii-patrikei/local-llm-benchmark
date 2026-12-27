using Printf

# High precision: 256 bits is about 77 decimal digits.  This is far more
# than the 30 decimal places needed for a(1)..a(10), and it absorbs the
# amplification of rounding errors when iterating the orbit up to
# 2^15 steps while extrapolating the limits.
setprecision(BigFloat, 256)

# Test the column-major order of Julia arrays on a small 3 x 4 pattern.
# M[i, j] is stored with i varying fastest, so the linear indices
# 1, 2, 3, ... run down the first column, then the second column, etc.
function check_array_order()
    M = [i + j for i in 1:3, j in 1:4]
    linear = [M[k] for k in 1:length(M)]
    # First column: M[1,1], M[2,1], M[3,1] = 2, 3, 4.
    # Second column: M[1,2], M[2,2], M[3,2] = 3, 4, 5.
    if linear != [2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6, 7]
        error("array linear order is not column-major as expected")
    end
    # The row / column entries themselves:
    if !(M[1, 1] == 2 && M[3, 4] == 7 && M[2, 3] == 5)
        error("array indexing test failed")
    end
    return M
end

# x_N(a): start at x_0 = 0 and iterate x -> 1 - a * x^4, N times.
function orbit_value(a::BigFloat, N::Int)
    x = BigFloat(0)
    for _ in 1:N
        x = 1 - a * x^4
    end
    return x
end

# Bisect a bracket [lo, hi] on which orbit_value changes sign.
# Returns a midpoint with hi - lo < 1e-40, far below the required
# 1e-25 accuracy for a.
function bisect_root(lo::BigFloat, hi::BigFloat, N::Int, flo::BigFloat)
    tol = BigFloat("1e-40")
    for _ in 1:200
        mid = (lo + hi) / 2
        fm = orbit_value(mid, N)
        if fm == 0
            return mid
        elseif sign(fm) == sign(flo)
            lo = mid
            flo = fm
        else
            hi = mid
        end
        if hi - lo < tol
            break
        end
    end
    return (lo + hi) / 2
end

# Find the first root of orbit_value(., N) strictly after `prev`.
# Start a short distance above `prev` (where the sign is that just
# above the previous root), then scan in steps of `h`.  The first
# sign change brackets the next superstable value; bisect it.
# This is the smallest a with first return after exactly N steps:
# every earlier root of the same N is a previous a(k), k < n,
# and there is no other root between `prev` and this one at the
# step sizes used below.
function find_next_root(prev::BigFloat, N::Int, h::BigFloat, offset::BigFloat, maxsteps::Int)
    lo = prev + offset
    flo = orbit_value(lo, N)
    for i in 1:maxsteps
        cand = lo + i * h
        fc = orbit_value(cand, N)
        if fc == 0
            return cand
        elseif sign(fc) != sign(flo)
            return bisect_root(lo, cand, N, flo)
        end
        lo = cand
        flo = fc
    end
    error("no sign change found in scan")
end

function delta_of(a_n::BigFloat, a_nm1::BigFloat, a_nm2::BigFloat)
    return (a_nm1 - a_nm2) / (a_n - a_nm1)
end

# Compute a(1) .. a(15).  The first six use fixed scan steps that are
# small compared with the spacing between successive roots; from
# n = 7 on, the step is estimated from the previous difference divided
# by the previous delta, divided by 16.
function compute_a_values()
    a = Vector{BigFloat}(undef, 15)
    a[1] = BigFloat(1)
    a[2] = find_next_root(a[1], 4, BigFloat("0.01"), BigFloat("0.001"), 100)
    a[3] = find_next_root(a[2], 8, BigFloat("0.005"), BigFloat("0.001"), 100)
    a[4] = find_next_root(a[3], 16, BigFloat("0.001"), BigFloat("0.0001"), 100)
    a[5] = find_next_root(a[4], 32, BigFloat("0.0001"), BigFloat("0.00001"), 100)
    a[6] = find_next_root(a[5], 64, BigFloat("0.00001"), BigFloat("0.000001"), 100)
    for n in 7:15
        prevdiff = a[n - 1] - a[n - 2]
        delta_prev = delta_of(a[n - 1], a[n - 2], a[n - 3])
        diff_est = prevdiff / delta_prev
        a[n] = find_next_root(a[n - 1], 2^n, diff_est / 16, diff_est / 100, 200)
    end
    return a
end

function write_steps_csv(a::Vector{BigFloat})
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            a_str = @sprintf("%.30f", a[n])
            delta_str = n <= 2 ? "0" : @sprintf("%.15f", delta_of(a[n], a[n - 1], a[n - 2]))
            println(io, n, ",", a_str, ",", delta_str)
        end
    end
end

function main()
    check_array_order()
    a = compute_a_values()

    # Limits from the tail of the sequence.  The differences
    # delta(n) - delta(n-1) shrink geometrically with ratio
    # q about 0.29, so extrapolate delta from its last three values.
    d13 = delta_of(a[13], a[12], a[11])
    d14 = delta_of(a[14], a[13], a[12])
    d15 = delta_of(a[15], a[14], a[13])
    q = (d15 - d14) / (d14 - d13)
    delta_limit = d15 + (d15 - d14) * q / (1 - q)

    # The remaining differences form an approximately geometric tail
    # with ratio 1 / delta_limit, so the limit of a(n) is
    # a(15) + (a(15) - a(14)) / (delta_limit - 1).
    limit = a[15] + (a[15] - a[14]) / (delta_limit - 1)

    write_steps_csv(a)

    open("results.json", "w") do io
        println(io, "{\"delta\": ", @sprintf("%.12f", delta_limit),
                ", \"limit\": ", @sprintf("%.18f", limit), "}")
    end
end

main()
