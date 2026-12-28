using Printf

# Test Julia column-major storage on a 3 x 4 pattern.
function test_array_order()
    A = zeros(Float64, 3, 4)
    for c in 1:4
        for r in 1:3
            A[r, c] = (c - 1) * 3 + r
        end
    end
    # Column-major: vec(A) is column 1, then column 2, ...
    expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    @assert vec(A) == expected
    @assert A[2, 3] == 8.0
    @assert A[3, 1] == 3.0
    return true
end

# Evaluate z12 and dz12/dc for z0=0, z_{n}=z_{n-1}^2+c.
function eval_iter(c::ComplexF64)
    z = 0.0 + 0.0im
    w = 0.0 + 0.0im  # dz/dc
    for _ in 1:12
        w = 2.0 * z * w + 1.0
        z = z * z + c
    end
    return z, w
end

function newton_polish(c::ComplexF64)
    x = c
    last_step = Inf
    for _ in 1:100
        z, w = eval_iter(x)
        if w == 0
            return x, false
        end
        step = z / w
        x -= step
        last_step = abs(step)
        if last_step < 1e-14
            return x, true
        end
    end
    return x, last_step < 1e-12
end

# Phase of z12, computed stably when |z| becomes large.
# When |z| exceeds 20, the next iterate is dominated by z^2, so only
# its phase matters; c contributes < 2/400 rad and is dropped.
function eval_phase(c::ComplexF64)
    z = 0.0 + 0.0im
    large = false
    for _ in 1:12
        if large
            z = cis(2.0 * angle(z))
        else
            z = z * z + c
            if abs(z) > 20.0
                z = z / abs(z)
                large = true
            end
        end
    end
    return z
end

# Principal angle difference in (-pi, pi].
function angle_diff(a::ComplexF64, b::ComplexF64)
    # angle of b/a
    return angle(b / a)
end

# Sum of angle changes along a straight segment, adaptively splitting
# when the (principal) angle change is too large.
function segment_angle(a::ComplexF64, b::ComplexF64, fa::ComplexF64, fb::ComplexF64, depth::Int)
    d = angle_diff(fa, fb)
    if abs(d) <= 0.4 || depth >= 30
        return d
    end
    m = (a + b) / 2
    fm = eval_phase(m)
    if fm == 0
        return NaN
    end
    return segment_angle(a, m, fa, fm, depth + 1) +
           segment_angle(m, b, fm, fb, depth + 1)
end

# Winding number of P12(c)=z12(c) around a rectangle (counterclockwise).
# Returns -999 if a sampled point is exactly a root.
function winding_number(x0::Float64, x1::Float64, y0::Float64, y1::Float64)
    corners = [ComplexF64(x0, y0), ComplexF64(x1, y0), ComplexF64(x1, y1), ComplexF64(x0, y1)]
    # Pre-split each edge into pieces of length about 0.001 so the phase
    # cannot make several turns between consecutive samples.
    M = max(16, round(Int, max(x1 - x0, y1 - y0) * 5000))
    total = 0.0
    for i in 1:4
        j = i == 4 ? 1 : i + 1
        a = corners[i]
        b = corners[j]
        prev = a
        pv = eval_phase(a)
        if pv == 0
            return -999
        end
        for k in 1:M
            cur = a + (b - a) * (k / M)
            cv = eval_phase(cur)
            if cv == 0
                return -999
            end
            s = segment_angle(prev, cur, pv, cv, 0)
            if isnan(s)
                return -999
            end
            total += s
            prev = cur
            pv = cv
        end
    end
    return round(Int, total / (2 * pi))
end

function split_box(x0::Float64, x1::Float64, y0::Float64, y1::Float64)
    xm = (x0 + x1) / 2
    ym = (y0 + y1) / 2
    return [(x0, xm, y0, ym), (xm, x1, y0, ym),
            (x0, xm, ym, y1), (xm, x1, ym, y1)]
end

function find_all_roots()
    roots = ComplexF64[]
    stack = [( -2.05, 1.95, -2.05, 1.95 )]
    while !isempty(stack)
        box = pop!(stack)
        x0, x1, y0, y1 = box
        n = winding_number(x0, x1, y0, y1)
        if n == 0
            continue
        end
        if n == 1 && (x1 - x0) <= 0.0005 && (y1 - y0) <= 0.0005
            centre = ComplexF64((x0 + x1) / 2, (y0 + y1) / 2)
            r, ok = newton_polish(centre)
            if ok && x0 - 1e-6 <= real(r) <= x1 + 1e-6 && y0 - 1e-6 <= imag(r) <= y1 + 1e-6
                duplicate = false
                for q in roots
                    if abs(q - r) < 1e-9
                        duplicate = true
                        break
                    end
                end
                if !duplicate
                    push!(roots, r)
                    continue
                end
            end
            # Fall through: split further.
        end
        if (x1 - x0) < 1e-6 && (y1 - y0) < 1e-6
            # Should not happen; give up on this box.
            continue
        end
        for sub in reverse(split_box(x0, x1, y0, y1))
            push!(stack, sub)
        end
    end
    return roots
end

# Check whether any of z1..z11 is zero (to tolerance).
function has_early_zero(c::ComplexF64)
    z = 0.0 + 0.0im
    for _ in 1:11
        z = z * z + c
        if abs(z) < 1e-9
            return true
        end
    end
    return false
end

function main()
    test_array_order()
    roots = find_all_roots()
    println("roots of P12: ", length(roots))
    centres = ComplexF64[]
    for c in roots
        if !has_early_zero(c)
            # Snap very small imaginary parts to exactly zero (real roots).
            if abs(imag(c)) < 1e-9
                c = ComplexF64(real(c), 0.0)
            end
            push!(centres, c)
        end
    end
    println("primitive period-12 centres: ", length(centres))
    real_count = count(c -> imag(c) == 0.0, centres)
    println("real centres: ", real_count)

    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            # At least 15 decimal places.
            if imag(c) == 0.0
                @printf(io, "%.15f,%.15f\n", real(c), 0.0)
            else
                @printf(io, "%.15f,%.15f\n", real(c), imag(c))
            end
        end
    end
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n", length(centres), real_count)
    end
end

main()
