using Printf

# Period-12 centres: c with z_12 = 0 (z_0 = 0, z_{k+1} = z_k^2 + c)
# and z_1, ..., z_11 all non-zero.  Found by argument-principle
# subdivision in the complex plane (safe winding count) plus a
# separate one-dimensional scan on the real axis.

const NPERIOD = 12

# --- small array-order check (3 x 4, column-major storage) ---
function check_array_order()
    A = zeros(Float64, 3, 4)
    for j in 1:4
        for i in 1:3
            A[i, j] = 10.0 * j + i
        end
    end
    # Linear indices go down column 1, then column 2, ...
    expected = [11.0, 12.0, 13.0, 21.0, 22.0, 23.0, 31.0, 32.0, 33.0, 41.0, 42.0, 43.0]
    for k in 1:12
        if A[k] != expected[k]
            error("array order check failed at linear index $k")
        end
    end
    return true
end

# Evaluate z_n and its derivative dz_n/dc, capping magnitudes so
# escaping orbits do not overflow.  The cap preserves the argument
# of z (needed for the winding count).
function eval_z_w(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    w = 0.0 + 0.0im
    for _ in 1:n
        w = 2.0 * z * w + 1.0
        z = z * z + c
        if abs(z) > 100.0
            z *= 100.0 / abs(z)
        end
        if abs(w) > 1.0e6
            w *= 1.0e6 / abs(w)
        end
    end
    return (z, w)
end

function angle_diff(a::ComplexF64, b::ComplexF64)
    cross = a.real * b.imag - a.imag * b.real
    dot = a.real * b.real + a.imag * b.imag
    return atan(cross, dot)
end

# Winding number of z_n around a rectangle, computed with a
# derivative-bound safety test: a half-segment is accepted only
# when (half length) * max|w| < thresh * min|z|, so the image
# of the segment stays away from the origin and cannot wind
# around it unseen.
function winding_safe(rect::NTuple{4,Float64}, n::Int, thresh::Float64)
    x0, y0, x1, y1 = rect
    corners = [complex(x0, y0), complex(x1, y0), complex(x1, y1), complex(x0, y1)]
    total = 0.0
    for ei in 1:4
        a = corners[ei]
        b = corners[ei == 4 ? 1 : ei + 1]
        fa, wa = eval_z_w(a, n)
        fb, wb = eval_z_w(b, n)
        stack = [(a, b, fa, wa, fb, wb)]
        while !isempty(stack)
            sa, sb, sfa, swa, sfb, swb = pop!(stack)
            m = 0.5 * (sa + sb)
            fm, wm = eval_z_w(m, n)
            half_len = abs(sb - sa) / 2.0
            safe1 = half_len * max(abs(swa), abs(wm)) < thresh * min(abs(sfa), abs(fm))
            safe2 = half_len * max(abs(wm), abs(swb)) < thresh * min(abs(fm), abs(sfb))
            if safe1 && safe2
                total += angle_diff(sfa, fm) + angle_diff(fm, sfb)
            elseif abs(sb - sa) < 1.0e-7
                total += angle_diff(sfa, fm) + angle_diff(fm, sfb)
            else
                push!(stack, (m, sb, fm, wm, sfb, swb))
                push!(stack, (sa, m, sfa, swa, fm, wm))
            end
        end
    end
    return round(Int, total / (2.0 * pi))
end

# Exact (uncapped) z_n and derivative, used for Newton polishing
# starting close to a root (orbit stays bounded there).
function eval_z_deriv(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    w = 0.0 + 0.0im
    for _ in 1:n
        w = 2.0 * z * w + 1.0
        z = z * z + c
    end
    return (z, w)
end

function newton_polish(c0::ComplexF64, n::Int, cap::Float64)
    c = c0
    for _ in 1:50
        z, w = eval_z_deriv(c, n)
        if abs(z) < 1.0e-14
            return c
        end
        if w == 0
            return nothing
        end
        step = z / w
        if abs(step) > cap
            step *= cap / abs(step)
        end
        c = c - step
        if abs(step) < 2.0e-14
            return c
        end
    end
    z, _ = eval_z_deriv(c, n)
    if abs(z) < 1.0e-9
        return c
    end
    return nothing
end

function try_polish_in_box(x0::Float64, y0::Float64, x1::Float64, y1::Float64, n::Int)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    sx = x1 - x0
    sy = y1 - y0
    starts = [complex(cx, cy),
              complex(cx - 0.25 * sx, cy - 0.25 * sy),
              complex(cx + 0.25 * sx, cy - 0.25 * sy),
              complex(cx - 0.25 * sx, cy + 0.25 * sy),
              complex(cx + 0.25 * sx, cy + 0.25 * sy),
              complex(cx, cy - 0.25 * sy),
              complex(cx, cy + 0.25 * sy),
              complex(cx - 0.25 * sx, cy),
              complex(cx + 0.25 * sx, cy)]
    for s in starts
        c = newton_polish(s, n, 0.4 * max(sx, sy))
        if c !== nothing && x0 - 1.0e-9 <= c.real <= x1 + 1.0e-9 &&
           y0 - 1.0e-9 <= c.imag <= y1 + 1.0e-9
            return c
        end
    end
    return nothing
end

function find_roots_in_box(initial::NTuple{4,Float64}, n::Int, tol::Float64, min_size::Float64)
    found = ComplexF64[]
    stack = [initial]
    while !isempty(stack)
        x0, y0, x1, y1 = pop!(stack)
        cnt = winding_safe((x0, y0, x1, y1), n, 0.4)
        if cnt == 0
            continue
        end
        size = max(x1 - x0, y1 - y0)
        if cnt == 1 && size <= tol
            c = try_polish_in_box(x0, y0, x1, y1, n)
            if c !== nothing
                push!(found, c)
                continue
            end
            if size <= min_size
                continue
            end
        end
        if size <= min_size
            continue
        end
        xm = 0.5 * (x0 + x1)
        ym = 0.5 * (y0 + y1)
        push!(stack, (x0, y0, xm, ym))
        push!(stack, (xm, y0, x1, ym))
        push!(stack, (x0, ym, xm, y1))
        push!(stack, (xm, ym, x1, y1))
    end
    return found
end

function eval_real_z(x::Float64, n::Int)
    z = 0.0
    for _ in 1:n
        z = z * z + x
    end
    return z
end

function bisect_real_root(a::Float64, b::Float64, fa::Float64, n::Int)
    for _ in 1:60
        m = 0.5 * (a + b)
        fm = eval_real_z(m, n)
        if fa * fm <= 0.0
            b = m
        else
            a = m
            fa = fm
        end
    end
    return 0.5 * (a + b)
end

function find_real_roots(n::Int, h::Float64)
    # Grid from -2 to 0.25 with step h; sign changes are bisected.
    # Minimum spacing between real roots exceeds h, so no interval
    # contains more than one root.
    count = round(Int, (0.25 - (-2.0)) / h)
    vals = Vector{Float64}(undef, count + 1)
    for i in 0:count
        vals[i + 1] = eval_real_z(-2.0 + i * h, n)
    end
    roots = Float64[]
    for i in 1:count
        if vals[i] == 0.0
            push!(roots, -2.0 + (i - 1) * h)
        elseif vals[i] * vals[i + 1] < 0.0
            push!(roots, bisect_real_root(-2.0 + (i - 1) * h, -2.0 + i * h, vals[i], n))
        end
    end
    return roots
end

function is_primitive(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for k in 1:n - 1
        z = z * z + c
        if abs(z) <= 1.0e-9
            return false
        end
    end
    z = z * z + c
    return abs(z) < 1.0e-9
end

function main()
    check_array_order()

    # Split the initial rectangle into a 4 x 4 array of sub-rectangles
    # (stored column by column in the loops below) and process them
    # in parallel; each sub-rectangle is handled by its own stack.
    x0, y0, x1, y1 = (-2.3, -2.3, 1.3, 2.1)
    nx = 4
    ny = 4
    subrects = Vector{NTuple{4,Float64}}(undef, nx * ny)
    for j in 1:ny
        for i in 1:nx
            idx = (j - 1) * nx + i  # column-major index
            subrects[idx] = ((x0 + (i - 1) * (x1 - x0) / nx,
                              y0 + (j - 1) * (y1 - y0) / ny,
                              x0 + i * (x1 - x0) / nx,
                              y0 + j * (y1 - y0) / ny))
        end
    end

    per_thread = Vector{Vector{ComplexF64}}(undef, length(subrects))
    Threads.@threads for idx in 1:length(subrects)
        per_thread[idx] = find_roots_in_box(subrects[idx], NPERIOD, 1.0e-4, 1.0e-6)
    end

    all_roots = ComplexF64[]
    for v in per_thread
        append!(all_roots, v)
    end

    # Add every real root from the one-dimensional scan (this
    # catches the dense cluster of real roots near -2).
    for r in find_real_roots(NPERIOD, 5.0e-7)
        push!(all_roots, complex(r, 0.0))
    end

    # Keep only primitive roots and remove duplicates.
    prim = ComplexF64[]
    for c in all_roots
        if is_primitive(c, NPERIOD)
            push!(prim, c)
        end
    end
    sort!(prim, by = c -> (c.real, c.imag))
    uniq = ComplexF64[]
    for c in prim
        if isempty(uniq) || abs(c - uniq[end]) > 1.0e-7
            # snap values on the real axis exactly to 0
            if abs(c.imag) < 1.0e-9
                push!(uniq, complex(c.real, 0.0))
            else
                push!(uniq, c)
            end
        end
    end

    real_count = 0
    for c in uniq
        if c.imag == 0.0
            real_count += 1
        end
    end

    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in uniq
            println(io, @sprintf("%.15f,%.15f", c.real, c.imag))
        end
    end
    open("results.json", "w") do io
        println(io, "{\"centres\": $(length(uniq)), \"real\": $real_count}")
    end
    println("centres: $(length(uniq)), real: $real_count")
end

main()
