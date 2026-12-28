using Printf

# 256-bit BigFloat is far more than the 25 digits required for a(n);
# it also leaves a large margin against amplification through 2^18 steps.
setprecision(BigFloat, 256)

# Julia arrays are column-major: A[i, j] fills down a column before
# moving to the next column.  This checks that on a 3 x 4 pattern.
function check_array_order()
    A = Array{Int}(undef, 3, 4)
    idx = 1
    for j in 1:4
        for i in 1:3
            A[i, j] = idx
            idx += 1
        end
    end
    @assert size(A) == (3, 4)
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[2, 4] == 11 && A[3, 4] == 12
    return true
end

# x_0 = 0, x_{k} = 1 - a * x_{k-1}^4.  Return x_K.
function orbit_final(a::BigFloat, K::Int)
    x = BigFloat(0)
    for _ in 1:K
        x = 1 - a * x^4
    end
    return x
end

# Smallest root of orbit_final(a, 2^n) above prev = a(n-1).
# The root for period 2^(n-1) is also a root for period 2^n, so start
# a tiny epsilon above prev to get the sign just above prev.  Then scan
# upward in steps of (prev - prevprev)/20 (about a third of the
# expected next gap, since successive gaps shrink by about 7.3).
# The first sign change brackets the next root; bisect to 1e-34.
function find_root(prev::BigFloat, prevprev::BigFloat, n::Int)
    K = 1 << n
    if n == 2
        lo = BigFloat(1) + BigFloat("1e-12")
        step = BigFloat("0.01")
    else
        gap = prev - prevprev
        lo = prev + gap * BigFloat("1e-12")
        step = gap / 20
    end
    flo = orbit_final(lo, K)
    s = sign(flo)
    hi = lo + step
    while true
        fhi = orbit_final(hi, K)
        if sign(fhi) != s
            break
        end
        lo = hi
        hi += step
    end
    target = BigFloat("1e-34")
    while hi - lo > target
        mid = (lo + hi) / 2
        fm = orbit_final(mid, K)
        if fm == 0
            lo = mid
            hi = mid
            break
        elseif sign(fm) == s
            lo = mid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

function compute_a_values(nmax::Int)
    a = Vector{BigFloat}(undef, nmax)
    a[1] = BigFloat(1)
    for n in 2:nmax
        a[n] = find_root(a[n - 1], n >= 3 ? a[n - 2] : BigFloat(0), n)
    end
    return a
end

# delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1)), for n >= 3.
function delta_value(a::Vector{BigFloat}, n::Int)
    return (a[n - 1] - a[n - 2]) / (a[n] - a[n - 1])
end

# Estimate the limits from a(1)..a(nmax), with nmax = 18.
# delta(n) - delta_limit decays geometrically with ratio about 0.29,
# so the last three deltas give delta_limit by geometric extrapolation.
# Then the remaining tail of a(n) is geometric with that delta:
#   a_limit = a(nmax) + (a(nmax) - a(nmax-1)) / (delta_limit - 1).
function extrapolate_limits(a::Vector{BigFloat}, nmax::Int)
    d_last = delta_value(a, nmax)
    d_prev = delta_value(a, nmax - 1)
    d_prev2 = delta_value(a, nmax - 2)
    r = (d_last - d_prev) / (d_prev - d_prev2)
    delta_limit = d_last + (d_last - d_prev) * r / (1 - r)
    last_gap = a[nmax] - a[nmax - 1]
    limit = a[nmax] + last_gap / (delta_limit - 1)
    return delta_limit, limit
end

function write_steps_csv(a::Vector{BigFloat})
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            if n <= 2
                println(io, string(n, ",", @sprintf("%.30f", a[n]), ",0"))
            else
                println(io, string(n, ",", @sprintf("%.30f", a[n]),
                    ",", @sprintf("%.20f", delta_value(a, n))))
            end
        end
    end
end

function write_results_json(delta_limit::BigFloat, limit::BigFloat)
    open("results.json", "w") do io
        write(io, string("{\"delta\": ", @sprintf("%.15f", delta_limit),
            ", \"limit\": ", @sprintf("%.18f", limit), "}\n"))
    end
end

function main()
    check_array_order()
    a = compute_a_values(18)
    write_steps_csv(a)
    delta_limit, limit = extrapolate_limits(a, 18)
    write_results_json(delta_limit, limit)
end

main()
