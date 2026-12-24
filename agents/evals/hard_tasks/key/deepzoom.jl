# Deep zoom with one orbit in big numbers. Every point only keeps its small distance from that orbit, and that fits into ordinary numbers.
const COLS, ROWS, STEPS = 240, 160, 5000

function orbit(x::BigFloat, y::BigFloat)
    X, Y = zeros(STEPS + 1), zeros(STEPS + 1)                 # X[m + 1] is the real part after step m
    a, b = big(0.0), big(0.0)
    for m in 1:STEPS
        a, b = a * a - b * b + x, 2 * a * b + y
        a * a + b * b > 4 && error("the middle leaves the set, take another orbit")
        X[m+1], Y[m+1] = a, b
    end
    X, Y
end

function count_steps(X, Y, cx, cy)
    u = v = 0.0                                               # z minus the orbit
    m = 0
    @inbounds for n in 1:STEPS
        p, q = X[m+1], Y[m+1]
        u, v = 2 * (p * u - q * v) + (u * u - v * v) + cx, 2 * (p * v + q * u) + 2 * u * v + cy
        m += 1
        a, b = X[m+1] + u, Y[m+1] + v
        size = a * a + b * b
        size > 4 && return n
        if size < u * u + v * v                               # z is closer to 0 than to the orbit: start again at its beginning
            u, v, m = a, b, 0
        end
    end
    0
end

function main()
    setprecision(BigFloat, 400)
    x, y = [parse(BigFloat, split(line)[2]) for line in readlines("centre.txt")]
    X, Y = orbit(x, y)
    counts = Matrix{UInt16}(undef, COLS, ROWS)                # the columns of Julia are the rows of the file
    Threads.@threads :dynamic for i in 0:ROWS-1
        for j in 0:COLS-1
            counts[j+1, i+1] = count_steps(X, Y, (j - 120) * 3e-52, (80 - i) * 3e-52)
        end
    end
    open(f -> write(f, htol.(counts)), "counts.bin", "w")
    open("results.json", "w") do f
        println(f, "{\"inside\": ", count(iszero, counts), ", \"smallest\": ", Int(minimum(filter(>(0), counts))), ", \"total\": ", sum(Int, counts), "}")
    end
end

main()
