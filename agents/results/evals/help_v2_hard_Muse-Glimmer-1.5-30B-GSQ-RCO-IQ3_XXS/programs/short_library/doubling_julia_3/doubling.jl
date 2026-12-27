using Printf

setprecision(BigFloat, 256)

# Orbit of the critical point: x0 = 0, x(k) = 1 - a*x(k-1)^4.
function iterate_orbit(a::BigFloat, steps::Int)::BigFloat
    x = BigFloat(0)
    for _ in 1:steps
        x = 1 - a * x^4
    end
    return x
end

# Julia arrays are column-major: A[i, j] with i the row.
# Test the order on a small 3 x 4 pattern before using any array.
function check_array_order()
    A = zeros(Int, 3, 4)
    for j in 1:4
        for i in 1:3
            A[i, j] = (j - 1) * 3 + i
        end
    end
    # Column-major fill: first column is 1,2,3, then 4,5,6, ...
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    # Column-wise traversal gives 1..12 in order.
    seen = Int[]
    for j in 1:4
        for i in 1:3
            push!(seen, A[i, j])
        end
    end
    @assert seen == collect(1:12)
    return true
end

# Find the first sign change of x_{2^n}(a) for a > prev, scanning
# with a step much smaller than the previous gap, then bisect.
function find_root(n::Int, prev::BigFloat, prev_gap::BigFloat)::BigFloat
    m = 1 << n
    step = prev_gap / 20
    a = prev + step
    v1 = iterate_orbit(a, m)
    while true
        a2 = a + step
        v2 = iterate_orbit(a2, m)
        if sign(v1) != sign(v2)
            lo = a
            hi = a2
            flo = v1
            tol = BigFloat("1e-35")
            for _ in 1:200
                if hi - lo <= tol
                    break
                end
                mid = (lo + hi) / 2
                vm = iterate_orbit(mid, m)
                if sign(vm) == sign(flo)
                    lo = mid
                    flo = vm
                else
                    hi = mid
                end
            end
            return (lo + hi) / 2
        end
        a = a2
        v1 = v2
        if a > BigFloat(3)
            error("no bracket found for n = $n")
        end
    end
end

function compute_values()
    vals = Vector{BigFloat}(undef, 10)
    vals[1] = BigFloat(1)
    prev_gap = BigFloat(1)
    for n in 2:10
        vals[n] = find_root(n, vals[n - 1], prev_gap)
        prev_gap = vals[n] - vals[n - 1]
    end
    return vals
end

function compute_deltas(vals::Vector{BigFloat})
    # delta[n] for n = 3..10; indices 1..8 in the returned vector.
    deltas = Vector{BigFloat}(undef, 8)
    for n in 3:10
        deltas[n - 2] = (vals[n - 1] - vals[n - 2]) / (vals[n] - vals[n - 1])
    end
    return deltas
end

# Extrapolate the limits. The successive differences of delta(n)
# are approximately geometric with ratio q estimated from the
# last three deltas. Predict delta(11), delta(12), ... with
# that ratio, divide the last gap by each predicted delta, and
# sum the resulting (rapidly shrinking) future gaps.
function extrapolate_limits(vals::Vector{BigFloat}, deltas::Vector{BigFloat})
    d9 = deltas[7]
    d10 = deltas[8]
    d8 = deltas[6]
    q = (d10 - d9) / (d9 - d8)
    diff = d10 - d9
    cur_delta = d10
    gap = vals[10] - vals[9]
    limit = vals[10]
    for _ in 1:100
        diff *= q
        cur_delta += diff
        gap /= cur_delta
        limit += gap
        if gap < BigFloat("1e-30") && abs(diff) < BigFloat("1e-18")
            break
        end
    end
    return cur_delta, limit
end

function main()
    check_array_order()
    vals = compute_values()
    deltas = compute_deltas(vals)
    delta_limit, limit = extrapolate_limits(vals, deltas)

    # Write steps.csv with a to 30 decimal places.
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            astr = @sprintf("%.30f", vals[n])
            if n <= 2
                println(io, "$n,$astr,0")
            else
                dstr = @sprintf("%.15f", deltas[n - 2])
                println(io, "$n,$astr,$dstr")
            end
        end
    end

    open("results.json", "w") do io
        dlim = @sprintf("%.15f", delta_limit)
        lim = @sprintf("%.15f", limit)
        println(io, "{\"delta\": $dlim, \"limit\": $lim}")
    end
end

main()
