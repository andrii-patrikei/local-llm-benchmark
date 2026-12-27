using Printf

const NPERIOD = 12

# Overflow-safe evaluation of f'(c)/f(c), using independent power-of-two
# scalings of z and dz. The ratio is unaffected by the scalings.
function log_deriv(c::ComplexF64)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    S = 1.0
    T = 1.0
    for _ in 1:NPERIOD
        Tnext = S * T
        dz = 2.0 * z * dz + 1.0 / Tnext
        T = Tnext
        if abs(dz) > 4.0
            dz /= 4.0
            T *= 4.0
        end
        z = z * z + c / (S * S)
        S = S * S
        if abs(z) > 4.0
            z /= 4.0
            S *= 4.0
        end
    end
    return (T / S) * (dz / z)
end

# Evaluate z_N and dz_N/dc starting from z0 = 0.
function eval_f_fp2(c::ComplexF64)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    for _ in 1:NPERIOD
        dz = 2.0 * z * dz + 1.0
        z = z * z + c
    end
    return z, dz
end

function orbit(c::ComplexF64)
    vals = Vector{ComplexF64}(undef, NPERIOD)
    z = 0.0 + 0.0im
    for k in 1:NPERIOD
        z = z * z + c
        vals[k] = z
    end
    return vals
end

# Scaled f(c): actual value divided by a positive power of two, so the
# direction (argument) is preserved and no overflow occurs.
function f_scaled(c::ComplexF64)
    z = 0.0 + 0.0im
    e = 0
    for _ in 1:NPERIOD
        if 2 * e < 1000
            z = z * z + c * exp2(-2.0 * e)
        else
            z = z * z
        end
        e = 2 * e
        if abs(z) > 4.0
            z /= 4.0
            e += 2
        end
    end
    return z
end

function angle_between(a::ComplexF64, b::ComplexF64)
    return atan(imag(b * conj(a)), real(b * conj(a)))
end

function traverse_edge(a::ComplexF64, b::ComplexF64, fa::ComplexF64, fb::ComplexF64, depth::Int)
    m = 0.5 * (a + b)
    fm = f_scaled(m)
    mn = min(abs(fa), abs(fb))
    if abs(fm) < mn
        mn = abs(fm)
    end
    if depth <= 0 || abs(fm - 0.5 * (fa + fb)) <= 0.001 * mn
        return angle_between(fa, fb)
    end
    return traverse_edge(a, m, fa, fm, depth - 1) +
           traverse_edge(m, b, fm, fb, depth - 1)
end

function winding_number(x0::Float64, y0::Float64, x1::Float64, y1::Float64)
    corners = [(x0 + y0 * 1.0im), (x1 + y0 * 1.0im), (x1 + y1 * 1.0im), (x0 + y1 * 1.0im)]
    total = 0.0
    for i in 1:4
        p1 = corners[i]
        p2 = corners[i % 4 + 1]
        total += traverse_edge(p1, p2, f_scaled(p1), f_scaled(p2), 40)
    end
    return round(Int, total / (2.0 * pi))
end

function newton_root(z::ComplexF64)
    for _ in 1:60
        f, fp = eval_f_fp2(z)
        step = f / fp
        z -= step
        if abs(step) < 1e-14
            return z
        end
    end
    # Last check: one more step magnitude
    f, fp = eval_f_fp2(z)
    if abs(f / fp) < 1e-12
        return z
    end
    return NaN + NaN * 1.0im
end

function process_box(x0::Float64, y0::Float64, x1::Float64, y1::Float64, roots::Vector{ComplexF64})
    cnt = winding_number(x0, y0, x1, y1)
    if cnt == 0
        return
    end
    width = x1 - x0
    if cnt == 1 && width <= 1e-5
        z0 = complex(0.5 * (x0 + x1), 0.5 * (y0 + y1))
        r = newton_root(z0)
        if !isnan(real(r)) && x0 - width <= real(r) <= x1 + width && y0 - width <= imag(r) <= y1 + width
            # deduplicate
            dup = false
            for q in roots
                if abs(q - r) < 1e-9
                    dup = true
                    break
                end
            end
            if !dup
                push!(roots, r)
            end
            return
        end
        # fall through to subdivision if Newton failed
    end
    if width <= 1e-9
        return
    end
    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)
    process_box(x0, y0, xm, ym, roots)
    process_box(xm, y0, x1, ym, roots)
    process_box(xm, ym, x1, y1, roots)
    process_box(x0, ym, xm, y1, roots)
end

function main()
    roots = ComplexF64[]
    process_box(-2.13, -2.13, 2.07, 2.07, roots)
    # Filter exact period NPERIOD: none of z1..z11 zero.
    centres = ComplexF64[]
    for c in roots
        vals = orbit(c)
        bad = false
        for k in 1:NPERIOD - 1
            if abs(vals[k]) < 1e-9
                bad = true
                break
            end
        end
        if !bad
            push!(centres, c)
        end
    end
    # Sort for determinism (any order allowed, but stable)
    sort!(centres, by = c -> (real(c), imag(c)))
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            y = imag(c)
            if abs(y) < 1e-12
                y = 0.0
            end
            # At least 15 decimal places
            @printf(io, "%.17f,%.17f\n", real(c), y)
        end
    end
    realcount = count(c -> abs(imag(c)) < 1e-12, centres)
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n", length(centres), realcount)
    end
    println("roots found: ", length(roots))
    println("centres: ", length(centres), " real: ", realcount)
end

main()
