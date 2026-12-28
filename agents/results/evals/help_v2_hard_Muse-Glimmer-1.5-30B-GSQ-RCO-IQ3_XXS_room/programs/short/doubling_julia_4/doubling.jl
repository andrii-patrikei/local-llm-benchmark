using Printf

# Small test of Julia's column-major array layout on a 3 x 4 pattern:
# A[i, j] is the entry in row i, column j; the linear index runs down
# columns first.  This function only checks that addressing is as expected.
function test_array_order()
    A = zeros(Int, 3, 4)
    for j in 1:4
        for i in 1:3
            A[i, j] = 10 * j + i
        end
    end
    @assert A[1, 1] == 11 && A[3, 1] == 13 && A[1, 4] == 41 && A[3, 4] == 43
    @assert A[1] == 11 && A[2] == 12 && A[4] == 21  # column-major linear order
    return true
end

# Sign sequence for the superstable cycle of period 2^n.
# S_1 = [+];  S_{n+1} = S_n, then a sign, then S_n again,
# where the inserted sign is '-' for odd n and '+' for even n.
# The returned array signs[k] is the sign of p_k in the forward cycle
# p_0 = 0, p_1 = 1, ..., p_{2^n - 1}, p_{2^n} = 0.
function build_signs(n::Int)
    signs = Int[1]
    for level in 1:(n - 1)
        inserted = (level % 2 == 1) ? -1 : 1
        new_signs = Vector{Int}(undef, 2 * length(signs) + 1)
        for k in 1:length(signs)
            new_signs[k] = signs[k]
        end
        new_signs[length(signs) + 1] = inserted
        for k in 1:length(signs)
            new_signs[length(signs) + 1 + k] = signs[k]
        end
        signs = new_signs
    end
    return signs
end

# Backward iteration from p_m = 0 (m = 2^n) using the given signs.
# Returns (p_1, dp_1/da).  Throws if an intermediate value exceeds 1,
# in which case the corresponding real preimage does not exist.
function backward_value(signs::Vector{Int}, a::BigFloat)
    p = BigFloat(0)
    dp = BigFloat(0)
    for k in length(signs):-1:1
        q = (BigFloat(1) - p) / a
        if q < 0
            error("backward iteration undefined: q < 0")
        end
        root = q ^ (BigFloat(1) / 4)
        # dp_k/da from differentiating p_k = sign * ((1-p_{k+1})/a)^(1/4)
        dq = -(dp / a) - q / a
        if q == 0
            droot = BigFloat(0)  # limit handled only when q is exactly 0
            # q = 0 would mean p_{k+1} = 1; derivative is singular in
            # general, but this case does not occur for the iterates used.
            droot = BigFloat(0)
        else
            droot = (BigFloat(1) / 4) * q ^ (BigFloat(-3) / 4) * dq
        end
        p = signs[k] * root
        dp = signs[k] * droot
    end
    return p, dp
end

# Solve p_1(a) = 1 by Newton iteration (analytic derivative).
function solve_a(n::Int, guess::BigFloat)
    signs = build_signs(n)
    a = guess
    for _ in 1:60
        p, dp = backward_value(signs, a)
        resid = p - 1
        if abs(resid) < BigFloat(10)^-90
            return a
        end
        step = resid / dp
        a -= step
        if abs(step) < BigFloat(10)^-40
            p, dp = backward_value(signs, a)
            if abs(p - 1) < BigFloat(10)^-80
                return a
            end
        end
    end
    error("Newton iteration did not converge for n = $n")
end

# Forward orbit check: x_0 = 0, x_k = 1 - a * x_{k-1}^4.
function forward_orbit(a::BigFloat, m::Int)
    xs = Vector{BigFloat}(undef, m + 1)
    xs[1] = BigFloat(0)
    for k in 2:(m + 1)
        xs[k] = BigFloat(1) - a * xs[k - 1]^4
    end
    return xs
end

function main()
    test_array_order()
    setprecision(BigFloat, 256)

    maxn = 18
    avals = Vector{BigFloat}(undef, maxn)
    avals[1] = BigFloat(1)
    avals[2] = solve_a(2, BigFloat("1.5"))
    avals[3] = solve_a(3, BigFloat("1.63"))
    for n in 4:maxn
        # Extrapolated guess from the ratio of the last two differences.
        r = (avals[n - 1] - avals[n - 2]) / (avals[n - 2] - avals[n - 3])
        guess = avals[n - 1] + r * (avals[n - 1] - avals[n - 2])
        avals[n] = solve_a(n, guess)
    end

    # Verify the first 10 values by a forward orbit (first return).
    for n in 1:10
        xs = forward_orbit(avals[n], 2^n)
        @assert abs(xs[end]) < BigFloat(10)^-60
        for k in 2:(2^n - 1)
            @assert abs(xs[k]) > BigFloat(10)^-8
        end
    end

    deltas = Vector{BigFloat}(undef, 10)
    deltas[1] = BigFloat(0)
    deltas[2] = BigFloat(0)
    for n in 3:10
        deltas[n] = (avals[n - 1] - avals[n - 2]) / (avals[n] - avals[n - 1])
    end

    open("steps.csv", "w") do io
        write(io, "n,a,delta\n")
        for n in 1:10
            # Format with full BigFloat precision (30 decimal places).
            a_str = format_bigfloat(avals[n], 30)
            d_str = format_bigfloat(deltas[n], 15)
            write(io, "$n,$a_str,$d_str\n")
        end
    end

    # Limits: geometric extrapolation from the last computed values.
    limit_a = geometric_limit(avals, maxn)
    # Delta limit from deltas for n up to maxn.
    dvals = Vector{BigFloat}(undef, maxn)
    for n in 3:maxn
        dvals[n] = (avals[n - 1] - avals[n - 2]) / (avals[n] - avals[n - 1])
    end
    delta_limit = geometric_limit(dvals, maxn)

    open("results.json", "w") do io
        write(io, "{\"delta\": $(format_bigfloat(delta_limit, 12)), \"limit\": $(format_bigfloat(limit_a, 15))}\n")
    end
    println("a10 = ", format_bigfloat(avals[10], 30))
    println("limit = ", format_bigfloat(limit_a, 15))
    println("delta limit = ", format_bigfloat(delta_limit, 12))
end

# Format a BigFloat with exactly `places` digits after the decimal point.
function format_bigfloat(x::BigFloat, places::Int)
    # Split into integer and fractional parts using integer arithmetic.
    intpart = BigInt(floor(x))
    frac = x - BigFloat(intpart)
    digits = ""
    for _ in 1:places
        frac *= 10
        d = BigInt(floor(frac))
        digits *= string(d)
        frac -= BigFloat(d)
    end
    # Handle a possible rounding carry in the last digit.
    # (Residual frac < 1 here, so no carry is needed; digits are exact
    # truncations.  Newton values are accurate far beyond `places`.)
    return string(intpart) * "." * digits
end

# Estimate the limit of a sequence whose successive differences decay
# geometrically, using the last three terms; average estimates from the
# last few indices for stability.
function geometric_limit(v::Vector{BigFloat}, maxn::Int)
    estimates = BigFloat[]
    for k in (maxn - 3):maxn
        d1 = v[k] - v[k - 1]
        d0 = v[k - 1] - v[k - 2]
        r = d1 / d0
        estimates = push!(estimates, v[k] + d1 * r / (BigFloat(1) - r))
    end
    s = BigFloat(0)
    for e in estimates
        s += e
    end
    return s / length(estimates)
end

main()
