using Printf

# Column-major sanity check on a 3 x 4 pattern: A[r,c] is the
# r-th entry of column c, so filling column by column gives
# A = [1 4 7 10; 2 5 8 11; 3 6 9 12].
function check_array_order()
    A = reshape(collect(1:12), 3, 4)
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    return true
end

# One orbit value after `steps` iterations, starting from x0 = 0.
function orbit_value(a::T, steps::Int) where {T}
    x = zero(T)
    for _ in 1:steps
        x = 1 - a * x^4
    end
    return x
end

# All orbit values x1 .. x_steps.
function orbit_values(a::T, steps::Int) where {T}
    vals = Vector{T}(undef, steps)
    x = zero(T)
    for k in 1:steps
        x = 1 - a * x^4
        vals[k] = x
    end
    return vals
end

# Bisection for a sign change of x_{steps}(a) on [lo, hi].
function bisect_root(steps::Int, lo::T, hi::T) where {T}
    flo = orbit_value(lo, steps)
    for _ in 1:120
        mid = (lo + hi) / 2
        fm = orbit_value(mid, steps)
        if flo * fm <= 0
            hi = mid
        else
            lo = mid
            flo = fm
        end
    end
    return (lo + hi) / 2
end

# Is `a` a clean root: x_steps(a) = 0 (to tolerance) but no earlier
# orbit value is (near) zero?
function is_clean(a::T, steps::Int, tol::T) where {T}
    vals = orbit_values(a, steps)
    if abs(vals[end]) > tol
        return false
    end
    for k in 1:(steps - 1)
        if abs(vals[k]) <= tol
            return false
        end
    end
    return true
end

# Scan [lo, hi] in `subdiv` equal steps, return the first root of
# x_steps(a) that is clean.  Divisor roots (first return at a proper
# divisor of steps) are skipped.
function first_clean_root(steps::Int, lo::T, hi::T, subdiv::Int, tol::T) where {T}
    step = (hi - lo) / subdiv
    a_prev = lo + step
    v_prev = orbit_value(a_prev, steps)
    for i in 2:subdiv
        a_cur = lo + i * step
        v_cur = orbit_value(a_cur, steps)
        if v_prev * v_cur < 0
            r = bisect_root(steps, a_prev, a_cur)
            if is_clean(r, steps, tol)
                return r
            end
        end
        a_prev = a_cur
        v_prev = v_cur
    end
    error("no clean root found")
end

check_array_order()

# BigFloat with 200 bits: far more than the 30 decimal places needed.
setprecision(BigFloat, 200)
Big = BigFloat

a_vals = Vector{Big}(undef, 10)
a_vals[1] = Big(1)

# n = 2: scan (1, 2) in steps of 0.001.
a_vals[2] = first_clean_root(4, Big(1), Big(2), 1000, Big(10)^-30)

# n >= 3: the next a(n) lies within the previous increment
# (increments decrease geometrically), and 2000 subdivisions of that
# window resolve every root in it.
for n in 3:10
    steps = 2^n
    prev = a_vals[n - 1]
    width = prev - a_vals[n - 2]
    a_vals[n] = first_clean_root(steps, prev, prev + width, 2000, Big(10)^-30)
end

# Extra values a(11), a(12) in Float64, only to extrapolate the two
# limits.  Float64 is ample for the required limit accuracies.
extra = Vector{Float64}(undef, 2)
extra[1] = first_clean_root(2^11, Float64(a_vals[10]), Float64(a_vals[10]) + Float64(a_vals[10] - a_vals[9]), 2000, 1e-7)
extra[2] = first_clean_root(2^12, extra[1], extra[1] + (extra[1] - Float64(a_vals[10])), 2000, 1e-7)

# delta(n) for n >= 3. Keep BigFloat precision for the CSV deltas:
# Float64 rounding of a(n) (~1e-16) is comparable to the tiny
# increments a(n)-a(n-1) for n=9,10 and would spoil 1e-10 accuracy.
function delta_of(vals, n)
    return (vals[n - 1] - vals[n - 2]) / (vals[n] - vals[n - 1])
end

all_vals = vcat(Float64.(a_vals), extra)          # a(1) .. a(12)
d10 = delta_of(all_vals, 10)
d11 = delta_of(all_vals, 11)
d12 = delta_of(all_vals, 12)

# Limit of a(n): geometric tail beyond a(12).  The next increment
# is (a12-a11)/d12, and the tail sums to next_increment * d12/(d12-1)
# = (a12-a11)/(d12-1).
limit_a = all_vals[12] + (all_vals[12] - all_vals[11]) / (d12 - 1)

# Limit of delta(n): geometric extrapolation from the last three
# deltas, delta(n) = L + C * q^n with q from successive differences.
q_delta = (d12 - d11) / (d11 - d10)
limit_delta = (d12 - q_delta * d11) / (1 - q_delta)

open("steps.csv", "w") do io
    println(io, "n,a,delta")
    for n in 1:10
        d = n <= 2 ? BigFloat(0) : delta_of(a_vals, n)
        # a printed with 30 decimal places.
        line = string(n, ",", @sprintf("%.30f", a_vals[n]), ",", @sprintf("%.15f", d))
        println(io, line)
    end
end

open("results.json", "w") do io
    println(io, "{\"delta\": $(@sprintf("%.10f", limit_delta)), \"limit\": $(@sprintf("%.15f", limit_a))}")
end
