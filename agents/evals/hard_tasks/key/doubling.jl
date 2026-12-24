# The road into chaos with BigFloat (256 bits, 77 digits).
using Printf

function orbit(a, steps)                                      # x after so many steps from x = 0, and its derivative by a
    x = d = zero(a)
    for _ in 1:steps
        x, d = 1 - a * x^4, -x^4 - 4 * a * x^3 * d
    end
    x, d
end

function next(a, n)                                           # the first zero of x after 2^n steps above the last one
    gap = (a[end] - a[end-1]) / 100
    low = a[end] + gap
    s = sign(orbit(low, 2^n)[1])
    while sign(orbit(low + gap, 2^n)[1]) == s
        low += gap
    end
    high = low + gap
    for _ in 1:20
        middle = (low + high) / 2
        sign(orbit(middle, 2^n)[1]) == s ? (low = middle) : (high = middle)
    end
    for _ in 1:6
        x, d = orbit(low, 2^n)
        low -= x / d
    end
    low
end

function main()
    a = BigFloat[0, 1]                                        # a[1] only says how far to look for a(2)
    for n in 2:10
        push!(a, next(a, n))
    end
    popfirst!(a)
    delta = [n < 3 ? big(0.0) : (a[n-1] - a[n-2]) / (a[n] - a[n-1]) for n in 1:10]
    open("steps.csv", "w") do f
        println(f, "n,a,delta")
        for n in 1:10
            @printf(f, "%d,%.32f,%.20f\n", n, a[n], delta[n])
        end
    end
    # the differences of delta shrink by nearly the same factor each time, so the rest of the way is a geometric series
    p, q = delta[9] - delta[8], delta[10] - delta[9]
    best = delta[10] + q^2 / (p - q)
    open(f -> @printf(f, "{\"delta\": %.12f, \"limit\": %.16f}\n", best, a[10] + (a[10] - a[9]) / (best - 1)), "results.json", "w")
end

main()
