const STEPS = 1000

function simple(x, y)
    a = b = 0.0
    for n in 1:STEPS
        a, b = a * a - b * b + x, 2 * a * b + y
        a * a + b * b > 4 && return UInt16(n)
    end
    UInt16(0)
end

function fast(x, y)
    q = (x - 0.25)^2 + y^2                                    # the two largest parts of the set need no steps
    (q * (q + x - 0.25) <= 0.25 * y^2 || (x + 1)^2 + y^2 <= 0.0625) && return UInt16(0)
    simple(x, y)
end

function grid(f, n)
    out = Matrix{UInt16}(undef, n, n)                         # out[j, i]: the columns of Julia are the rows of the picture
    Threads.@threads :dynamic for i in 0:n-1
        for j in 0:n-1
            out[j+1, i+1] = f(-2 + 2.5 * j / (n - 1), 1.25 - 2.5 * i / (n - 1))
        end
    end
    out
end

function main()
    grid(simple, 60) == grid(fast, 60) || error("the two versions differ")
    seconds = @elapsed counts = grid(fast, 2000)
    open(f -> write(f, htol.(counts)), "counts.bin", "w")
    open(f -> println(f, "{\"area\": ", count(iszero, counts) / length(counts) * 6.25, ", \"seconds\": ", seconds, "}"), "results.json", "w")
end

main()
