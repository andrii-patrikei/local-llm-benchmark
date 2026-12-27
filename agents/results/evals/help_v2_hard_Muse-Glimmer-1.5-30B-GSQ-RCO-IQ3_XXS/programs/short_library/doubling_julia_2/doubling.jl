using Printf

# f(x) = 1 - a*x^4, x0 = 0, x(k) = f(x(k-1)).
# F_n(a) = x_{2^n}(a).  a(n) is the first root of F_n greater than a(n-1)
# (F_n also vanishes at all earlier a(k), k < n).

function orbit_value(a::BigFloat, steps::Int)::BigFloat
    x = BigFloat(0)
    for _ in 1:steps
        x = BigFloat(1) - a * x^4
    end
    return x
end

function bisect_root(lo::BigFloat, hi::BigFloat, steps::Int, tol::BigFloat)::BigFloat
    fl = orbit_value(lo, steps)
    fr = orbit_value(hi, steps)
    if fl == 0
        return lo
    end
    if fl * fr > 0
        error("no sign change in bracket lo=$lo hi=$hi fl=$fl fr=$fr steps=$steps")
    end
    l = lo
    r = hi
    while r - l > tol
        m = (l + r) / 2
        fm = orbit_value(m, steps)
        if fl * fm <= 0
            r = m
            fr = fm
        else
            l = m
            fl = fm
        end
    end
    return (l + r) / 2
end

# Julia stores arrays column by column: element (row, col) is at
# position (col-1)*nrows + row in linear order.  Test on a 3 x 4 pattern.
function test_column_major()::Nothing
    M = zeros(Int, 3, 4)
    for col in 1:4
        for row in 1:3
            M[row, col] = (col - 1) * 3 + row
        end
    end
    @assert M[1, 1] == 1 && M[2, 1] == 2 && M[3, 1] == 3
    @assert M[1, 2] == 4 && M[2, 2] == 5 && M[3, 2] == 6
    @assert M[1, 4] == 10 && M[3, 4] == 12
    @assert M[2, 3] == 8
    # linear indexing follows column-major order
    @assert vec(M)[4] == M[1, 2]
    return nothing
end

function format_fixed(x::BigFloat, places::Int)::String
    scale = BigInt(10)^places
    scaled = round(BigInt, x * BigFloat(scale))
    neg = scaled < 0
    digits = string(abs(scaled))
    if length(digits) <= places
        digits = string(repeat('0', places - length(digits) + 1)) * digits
    end
    intpart = digits[1:(length(digits) - places)]
    fracpart = digits[(length(digits) - places + 1):end]
    return (neg ? "-" : "") * intpart * "." * fracpart
end

function compute_sequence(max_n::Int, tol::BigFloat)::Vector{BigFloat}
    a = Vector{BigFloat}()
    push!(a, BigFloat(1))  # a(1): x2 = 1 - a = 0
    # a(2): bracket just above 1 and at 1.6
    lo2 = BigFloat(1) + BigFloat("1e-12")
    hi2 = BigFloat("1.6")
    push!(a, bisect_root(lo2, hi2, 1 << 2, tol))
    for n in 3:max_n
        lo = a[end]
        gap = a[end] - a[end - 1]
        l = lo + gap * BigFloat("1e-12")
        hi = lo + gap / BigFloat(6)
        push!(a, bisect_root(l, hi, 1 << n, tol))
    end
    return a
end

function delta_limit_from(deltas::Vector{BigFloat})::BigFloat
    # deltas[n] for n = 3..max_n (1-based in this vector by n).
    # Assume the last differences shrink geometrically and extrapolate.
    d_last = deltas[end]
    d_prev = deltas[end - 1]
    d_prev2 = deltas[end - 2]
    r = (d_last - d_prev) / (d_prev - d_prev2)
    # Guard against a spurious ratio; fall back to the last delta.
    if !(r > BigFloat("0.1") && r < BigFloat("0.9"))
        return d_last
    end
    return d_last + (d_last - d_prev) * r / (BigFloat(1) - r)
end

function main()::Nothing
    test_column_major()
    setprecision(BigFloat, 256)
    tol = BigFloat("1e-32")
    a = compute_sequence(16, tol)

    # steps.csv: n = 1..10, a to 30 decimal places, delta to 12 places.
    open("steps.csv", "w") do io
        println(io, "n,a,delta")
        for n in 1:10
            dstr = n <= 2 ? "0" : format_fixed((a[n - 1] - a[n - 2]) / (a[n] - a[n - 1]), 12)
            println(io, "$n,$(format_fixed(a[n], 30)),$dstr")
        end
    end

    deltas = Vector{BigFloat}(undef, 16)
    for n in 3:16
        deltas[n] = (a[n - 1] - a[n - 2]) / (a[n] - a[n - 1])
    end
    dlim = delta_limit_from(deltas)
    # Tail after a(16): gaps shrink by (approximately) dlim each step.
    limit = a[16] + (a[16] - a[15]) / (dlim - BigFloat(1))
    open("results.json", "w") do io
        println(io, "{\"delta\": $(format_fixed(dlim, 12)), \"limit\": $(format_fixed(limit, 15))}")
    end
    println("a10 = ", format_fixed(a[10], 30))
    println("delta_limit = ", format_fixed(dlim, 12))
    println("limit = ", format_fixed(limit, 15))
    return nothing
end

main()
