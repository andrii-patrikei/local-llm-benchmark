# Period-doubling cascade for f(x) = 1 - a*x^4, starting at x0 = 0.
# a(n) is the smallest a for which the first return to 0 is after exactly
# 2^n steps.  That is a simple root of x_{2^n}(a) = 0 which is larger
# than a(n-1); all earlier a(k), k < n, are also roots of the same
# function, but the first new root after a(n-1) is a(n).
# The roots are found in BigFloat (256 bits) by scanning upward from
# a(n-1) with a step much smaller than the previous gap and then
# bisecting the first sign change.  Terms up to n = 16 are computed
# internally only to extrapolate the two limits; steps.csv contains
# n = 1..10 as requested.

function test_array_order()
    # Julia arrays are column-major: linear order goes down the first
    # column, then the second column, and so on.  Check this on a 3x4
    # pattern before using any array in the computation.
    m = reshape(collect(1:12), 3, 4)
    @assert m[1, 1] == 1
    @assert m[2, 1] == 2
    @assert m[3, 1] == 3
    @assert m[1, 2] == 4
    @assert m[2, 2] == 5
    @assert m[3, 2] == 6
    @assert m[1, 3] == 7
    @assert m[4] == 4
    @assert m[12] == 12
    return true
end

function iterate_f(a::BigFloat, m::Int)::BigFloat
    x = BigFloat(0)
    for _ in 1:m
        x2 = x * x
        x = 1 - a * (x2 * x2)
    end
    return x
end

function bisect_root(m::Int, lo::BigFloat, hi::BigFloat, flo::BigFloat)::BigFloat
    for _ in 1:120
        mid = (lo + hi) / 2
        fm = iterate_f(mid, m)
        if fm == 0
            return mid
        elseif sign(fm) == sign(flo)
            lo = mid
            flo = fm
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

function find_next(prev::BigFloat, step::BigFloat, m::Int)::BigFloat
    lo = prev + step
    flo = iterate_f(lo, m)
    for k in 2:1000
        hi = prev + BigFloat(k) * step
        fhi = iterate_f(hi, m)
        if fhi == 0
            return hi
        elseif sign(fhi) != sign(flo)
            return bisect_root(m, lo, hi, flo)
        end
        lo = hi
        flo = fhi
    end
    error("no sign change found for the next root")
end

function compute_a_values(nmax::Int)::Vector{BigFloat}
    a_vals = Vector{BigFloat}(undef, nmax)
    a_vals[1] = BigFloat(1)
    a_vals[2] = find_next(a_vals[1], BigFloat("0.01"), 4)
    for n in 3:nmax
        m = 1 << n
        step = (a_vals[n - 1] - a_vals[n - 2]) / BigFloat(100)
        a_vals[n] = find_next(a_vals[n - 1], step, m)
    end
    return a_vals
end

function delta_value(a_vals::Vector{BigFloat}, n::Int)::BigFloat
    return (a_vals[n - 1] - a_vals[n - 2]) / (a_vals[n] - a_vals[n - 1])
end

function format_decimal(x::BigFloat, digits::Int)::String
    # Printf does not format BigFloat, so round x * 10^digits to an
    # integer, split it into integer and fractional parts with BigInt,
    # and pad the fractional part to the requested number of digits.
    scaled = round(x * BigFloat(10)^digits)
    n = BigInt(scaled)
    divisor = BigInt(10)^digits
    intpart = div(n, divisor)
    fracpart = rem(n, divisor)
    return string(intpart) * "." * lpad(string(fracpart), digits, '0')
end

function write_steps_csv(a_vals::Vector{BigFloat})
    open("steps.csv", "w") do io
        write(io, "n,a,delta\n")
        for n in 1:10
            a_str = format_decimal(a_vals[n], 30)
            d_str = n <= 2 ? "0" : format_decimal(delta_value(a_vals, n), 15)
            write(io, "$n,$a_str,$d_str\n")
        end
    end
end

function write_results_json(a_vals::Vector{BigFloat}, nmax::Int)
    # Limit of a(n): geometric tail estimate from the last gap and
    # the last delta, a_inf ~= a_N + (a_N - a_{N-1}) / (delta_N - 1).
    d_last = delta_value(a_vals, nmax)
    limit_est = a_vals[nmax] + (a_vals[nmax] - a_vals[nmax - 1]) / (d_last - 1)
    # Limit of delta(n): geometric extrapolation of the last two
    # differences of delta, assuming their ratio stays near its
    # last value.
    d_prev = delta_value(a_vals, nmax - 1)
    d_prev2 = delta_value(a_vals, nmax - 2)
    r = (d_last - d_prev) / (d_prev - d_prev2)
    delta_est = d_last + (d_last - d_prev) * r / (1 - r)
    open("results.json", "w") do io
        write(io, "{\"delta\": $(format_decimal(delta_est, 15)), \"limit\": $(format_decimal(limit_est, 18))}\n")
    end
end

function main()
    setprecision(BigFloat, 256)
    test_array_order()
    a_vals = compute_a_values(16)
    write_steps_csv(a_vals)
    write_results_json(a_vals, 16)
end

main()
