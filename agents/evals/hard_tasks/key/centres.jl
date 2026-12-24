# All 2047 roots of z12(c) / c at the same time (Aberth's method). The roots with a smaller period (1, 2, 3, 4, 6) are taken out afterwards.
# The start decides: every point first follows its own outer ray until it is close to the edge of the set, where the roots are.
const PERIOD, N = 12, 2047

function orbit(c, steps)                                      # z after so many steps, and its derivative by c
    z = d = zero(c)
    for _ in 1:steps
        z, d = z * z + c, 2 * z * d + 1
    end
    z, d
end

function start(k)
    turns, far = (k + 0.3) / N, 100.0
    c = far^2 * cispi(2 * turns)
    for n in 1:PERIOD, part in 1:8
        goal = far^exp2(1 - part / 8) * cispi(2 * rem(turns * 2.0^(n - 1), 1))
        for _ in 1:6
            z, d = orbit(c, n)
            c -= (z - goal) / d
        end
    end
    c
end

function one_step(c, k)
    z, d = orbit(c[k], PERIOD)
    w, s = z / (d - z / c[k]), 0.0im
    for j in 1:N
        j != k && (s += 1 / (c[k] - c[j]))
    end
    w / (1 - w * s)
end

function main()
    c = [start(k) for k in 0:N-1]
    step = similar(c)
    for _ in 1:200
        Threads.@threads for k in 1:N
            step[k] = one_step(c, k)
        end
        c .-= step
        maximum(abs, step) < 1e-15 && break
    end
    for _ in 1:3                                              # the last digits
        for k in 1:N
            z, d = orbit(c[k], PERIOD)
            c[k] -= z / d
        end
    end
    filter!(p -> all(n -> abs(orbit(p, n)[1]) > 1e-9, (1, 2, 3, 4, 6)), c)
    c = [abs(imag(p)) < 1e-14 ? complex(real(p)) : p for p in c]
    open("centres.csv", "w") do f
        println(f, "x,y")
        foreach(p -> println(f, real(p), ",", imag(p)), c)
    end
    open(f -> println(f, "{\"centres\": ", length(c), ", \"real\": ", count(p -> imag(p) == 0, c), "}"), "results.json", "w")
end

main()
