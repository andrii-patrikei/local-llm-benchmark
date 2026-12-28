using Printf

# High precision: 256 bits is far more than the 30 decimal places needed.
setprecision(BigFloat, 256)

# Test Julia's column-major storage on a small 3 x 4 pattern.
# reshape fills column by column: first column 1,2,3; second 4,5,6; etc.
function check_column_major()
    A = reshape(collect(1:12), 3, 4)
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    @assert size(A) == (3, 4)
    return true
end

# Value x_steps of the orbit x_0 = 0, x_k = 1 - a * x_{k-1}^4.
function orbit_value(a::BigFloat, steps::Int)
    x = BigFloat(0)
    for _ in 1:steps
        x = 1 - a * x^4
    end
    return x
end

# Check that a gives a first return exactly at `steps`: every earlier
# iterate is (clearly) non-zero and the final iterate is (clearly) zero.
function check_first_return(a::BigFloat, steps::Int)
    x = BigFloat(0)
    for k in 1:steps
        x = 1 - a * x^4
        if k < steps
            if abs(x) <= BigFloat("1e-30")
                return false
            end
        end
    end
    return abs(x) <= BigFloat("1e-30")
end

# Find the first root of orbit_value(., steps) strictly above `lo`.
# `lo` itself is a root (period dividing `steps`); scan upward in steps
# of `step`, which is chosen smaller than the expected gap to the next
# root, then bisect the first sign change to far below 1e-25.
function find_next_root(lo::BigFloat, steps::Int, step::BigFloat)
    prev_a = lo + step / 100
    prev_v = orbit_value(prev_a, steps)
    a = lo + step
    while true
        v = orbit_value(a, steps)
        if v == 0
            return a
        elseif prev_v * v < 0
            lo_b = prev_a
            hi_b = a
            lo_v = prev_v
            for _ in 1:150
                mid = (lo_b + hi_b) / 2
                mid_v = orbit_value(mid, steps)
                if mid_v == 0
                    lo_b = mid
                    hi_b = mid
                    break
                elseif lo_v * mid_v < 0
                    hi_b = mid
                else
                    lo_b = mid
                    lo_v = mid_v
                end
            end
            return (lo_b + hi_b) / 2
        end
        prev_a = a
        prev_v = v
        a += step
        if a > BigFloat(3)
            error("no next root found below 3")
        end
    end
end

function main()
    check_column_major()

    # Compute a(1) .. a(12). The first ten are reported; a(11) and a(12)
    # are used only to extrapolate the two limits more accurately.
    max_n = 12
    avals = Vector{BigFloat}(undef, max_n)
    avals[1] = BigFloat(1)

    # a(2): first root of x_4 above a(1) = 1.
    avals[2] = find_next_root(avals[1], 2^2, BigFloat("0.1"))
    @assert check_first_return(avals[2], 2^2)

    for n in 3:max_n
        steps = 2^n
        step = (avals[n - 1] - avals[n - 2]) / 20
        avals[n] = find_next_root(avals[n - 1], steps, step)
        @assert check_first_return(avals[n], steps)
        println("a($n) = ", @sprintf("%.30f", avals[n]))
    end

    # delta(n) = (a(n-1) - a(n-2)) / (a(n) - a(n-1))
    deltas = Vector{BigFloat}(undef, max_n)
    deltas[1] = BigFloat(0)
    deltas[2] = BigFloat(0)
    for n in 3:max_n
        deltas[n] = (avals[n - 1] - avals[n - 2]) / (avals[n] - avals[n - 1])
    end
    for n in 3:10
        println("delta($n) = ", @sprintf("%.20f", deltas[n]))
    end

    # Write steps.csv for n = 1..10.
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            if n <= 2
                println(io, n, ",", @sprintf("%.30f", avals[n]), ",0")
            else
                println(io, n, ",", @sprintf("%.30f", avals[n]), ",", @sprintf("%.20f", deltas[n]))
            end
        end
    end

    # Limits: geometric tail estimate from the last computed pair.
    # If d = a(12) - a(11) and successive differences shrink by
    # delta(12), the remaining tail is d / (delta(12) - 1).
    d_last = avals[12] - avals[11]
    limit_est = avals[12] + d_last / (deltas[12] - 1)
    delta_est = deltas[12]

    open("results.json", "w") do io
        println(io, "{")
        println(io, "  \"delta\": ", @sprintf("%.10f", delta_est), ",")
        println(io, "  \"limit\": ", @sprintf("%.30f", limit_est))
        println(io, "}")
    end

    println("limit = ", @sprintf("%.30f", limit_est))
    println("delta limit = ", @sprintf("%.10f", delta_est))
end

main()
