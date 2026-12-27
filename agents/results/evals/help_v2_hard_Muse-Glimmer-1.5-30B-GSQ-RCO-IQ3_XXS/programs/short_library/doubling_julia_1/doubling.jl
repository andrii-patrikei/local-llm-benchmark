using Printf

# f(x) = 1 - a*x^4, orbit starting at x0 = 0.
# a(n) is the smallest a > 0 whose first return to 0 occurs after
# exactly 2^n steps, i.e. x_{2^n}(a) = 0 with no earlier return.
# The previous value a(n-1) is itself a root of x_{2^n}(a) = 0
# (its period divides 2^n), so a(n) is the next root above a(n-1).

setprecision(BigFloat, 256)

function orbit_value(a::BigFloat, steps::Int)::BigFloat
    x = BigFloat(0)
    for _ in 1:steps
        x = 1 - a * x^4
    end
    return x
end

# Julia arrays are column-major: A[i, j] is stored before A[i, j+1]
# is reached in linear order.  Test this on a 3 x 4 pattern.
function check_column_major()
    A = zeros(Int, 3, 4)
    for j in 1:4
        for i in 1:3
            A[i, j] = (j - 1) * 3 + i
        end
    end
    # Linear (column-major) order should be 1,2,3,4,5,6,...
    for k in 1:12
        @assert A[k] == k
    end
    @assert A[2, 3] == 8
    @assert A[3, 1] == 3
    @assert A[1, 4] == 10
    return A
end

# Find the first sign change of orbit_value(., steps) strictly above
# `lo`, by scanning, then bisect that bracket.
function next_a(steps::Int, lo::BigFloat, guess_gap::BigFloat)::BigFloat
    n_scan = 400
    upper = lo + 4 * guess_gap
    step = (upper - lo) / n_scan
    prev_a = lo + step
    prev_v = orbit_value(prev_a, steps)
    for k in 2:n_scan
        a = lo + k * step
        v = orbit_value(a, steps)
        if v == 0 || sign(v) != sign(prev_v)
            lo2 = prev_a
            hi2 = a
            vlo = prev_v
            for _ in 1:220
                mid = (lo2 + hi2) / 2
                vm = orbit_value(mid, steps)
                if vm == 0
                    lo2 = hi2 = mid
                    break
                elseif sign(vm) == sign(vlo)
                    lo2 = mid
                    vlo = vm
                else
                    hi2 = mid
                end
            end
            return (lo2 + hi2) / 2
        end
        prev_a = a
        prev_v = v
    end
    error("no sign change found above lo=$lo for steps=$steps")
end

function delta_limit_from(deltas::Vector{BigFloat})::BigFloat
    # deltas[3:10]; differences shrink approximately geometrically.
    d_last = deltas[end]
    diff_last = deltas[end] - deltas[end - 1]
    diff_prev = deltas[end - 1] - deltas[end - 2]
    q = diff_last / diff_prev
    return d_last + diff_last * q / (1 - q)
end

function main()
    check_column_major()

    as = BigFloat[]
    push!(as, BigFloat(1))  # a(1): x2 = 1 - a = 0
    push!(as, next_a(4, as[1], BigFloat("0.5")))  # a(2)

    for n in 3:10
        if n == 3
            guess_gap = (as[2] - as[1]) / BigFloat("6")
        else
            dprev = (as[n - 1] - as[n - 2]) / (as[n - 2] - as[n - 3])
            guess_gap = (as[n - 1] - as[n - 2]) / dprev
        end
        push!(as, next_a(2^n, as[n - 1], guess_gap))
    end

    deltas = zeros(BigFloat, 10)
    for n in 3:10
        deltas[n] = (as[n - 1] - as[n - 2]) / (as[n] - as[n - 1])
    end

    delta_inf = delta_limit_from(deltas)
    # Tail of the geometrically shrinking gaps, using delta_inf.
    limit_a = as[10] + (as[10] - as[9]) / (delta_inf - 1)

    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            a_str = @sprintf("%.30f", as[n])
            delta_str = n <= 2 ? "0" : @sprintf("%.30f", deltas[n])
            println(io, "$n,$a_str,$delta_str")
        end
    end

    open("results.json", "w") do io
        println(io, "{\"delta\": $(@sprintf("%.15f", delta_inf)), \"limit\": $(@sprintf("%.15f", limit_a))}")
    end
end

main()
