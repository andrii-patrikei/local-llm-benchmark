using Base.Threads
using Printf

# Test that a 3 x 4 Julia array is stored column by column:
# A[i,j] with i=1..3 (rows), j=1..4 (columns); linear index is j-1*3 + i.
function test_grid_order()
    A = reshape(collect(1:12), 3, 4)
    # column-major: first column is 1,2,3; second column is 4,5,6, ...
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    # explicit loops over rows then columns must reproduce the same layout
    for j in 1:4
        for i in 1:3
            @assert A[i, j] == (j - 1) * 3 + i
        end
    end
    return true
end

# Iterate z_{k+1} = z_k^2 + c starting from z_0 = 0, and the derivative dz/dc.
function orbit_and_deriv(c, n)
    z = zero(c)
    dz = zero(c)
    for _ in 1:n
        dz = 2 * z * dz + 1
        z = z * z + c
    end
    return z, dz
end

# Real version of the orbit, used for the real-axis scan.
function orbit_real(x, n)
    z = 0.0
    for _ in 1:n
        z = z * z + x
    end
    return z
end

# Smallest |z_k| for k = 1..n-1 (used to reject centres of smaller period).
function min_orbit(c, n)
    z = zero(c)
    m = Inf
    for _ in 1:n-1
        z = z * z + c
        m = min(m, abs(z))
    end
    return m
end

function min_orbit_real(x, n)
    z = 0.0
    m = Inf
    for _ in 1:n-1
        z = z * z + x
        m = min(m, abs(z))
    end
    return m
end

# A centre of period n: z_n = 0 and no earlier return to 0.
function verify_centre(c, n)
    z, _ = orbit_and_deriv(c, n)
    return abs(z) < 1e-10 && min_orbit(c, n) > 1e-8
end

function verify_centre_real(x, n)
    return abs(orbit_real(x, n)) < 1e-10 && min_orbit_real(x, n) > 1e-8
end

# Backward evaluation for one sign pattern.
# w = z_{n-1}; then c = -w^2, and for k = n-2 down to 1,
# w_k = signs[k] * sqrt(w_{k+1} - c).  The consistency condition is w_1 = c.
function eval_pattern(w, signs, n)
    c = -w * w
    wk1 = w
    dwk1 = one(w)
    dc = -2 * w
    for k in (n - 2):-1:1
        wk = signs[k] * sqrt(wk1 - c)
        dwk = (dwk1 - dc) / (2 * wk)
        wk1 = wk
        dwk1 = dwk
    end
    return wk1 - c, dwk1 - dc
end

function newton_pattern(w0, signs, n)
    w = w0
    for _ in 1:40
        F, dF = eval_pattern(w, signs, n)
        if abs(F) < 1e-14
            return w, true
        end
        if abs(dF) < 1e-14
            return w, false
        end
        dw = F / dF
        w -= dw
        if abs(dw) < 1e-14
            F2, _ = eval_pattern(w, signs, n)
            return w, abs(F2) < 1e-12
        end
        if abs(w) > 3
            return w, false
        end
    end
    F, _ = eval_pattern(w, signs, n)
    return w, abs(F) < 1e-12
end

# Search every sign pattern on a grid of starting values w.
function search_patterns(n, step)
    xs = collect(-2.0:step:2.0)
    ys = collect(-2.0:step:2.0)
    results = Vector{Vector{Complex{Float64}}}(undef, 1 << (n - 2))
    @threads for mask in 0:(1 << (n - 2)) - 1
        signs = Vector{Float64}(undef, n - 1)
        for k in 1:n-2
            signs[k] = ((mask >> (k - 1)) & 1 == 1) ? 1.0 : -1.0
        end
        found = Complex{Float64}[]
        for x in xs
            for y in ys
                w, ok = newton_pattern(Complex(x, y), signs, n)
                if !ok
                    continue
                end
                c = -w * w
                if !verify_centre(c, n)
                    continue
                end
                if !(any(abs(c - r) < 1e-9 for r in found))
                    push!(found, c)
                end
            end
        end
        # Conjugates of a centre are centres of the same pattern.
        extra = Complex{Float64}[]
        for c in found
            cc = conj(c)
            if !(any(abs(cc - r) < 1e-9 for r in found)) && verify_centre(cc, n)
                push!(extra, cc)
            end
        end
        append!(found, extra)
        results[mask + 1] = found
    end
    return vcat(results...)
end

# Polish a complex centre by Newton iteration on z_n(c) = 0.
function polish_complex(c, n)
    for _ in 1:50
        z, dz = orbit_and_deriv(c, n)
        if abs(z) < 1e-15
            break
        end
        if abs(dz) < 1e-15
            break
        end
        dc = z / dz
        c -= dc
        if abs(dc) < 1e-15
            break
        end
    end
    return c
end

# Polish a real centre by Newton iteration on the real orbit.
function polish_real(x, n)
    for _ in 1:50
        z = 0.0
        dz = 0.0
        for _ in 1:n
            dz = 2 * z * dz + 1
            z = z * z + x
        end
        if abs(z) < 1e-15 || abs(dz) < 1e-15
            break
        end
        dx = z / dz
        x -= dx
        if abs(dx) < 1e-15
            break
        end
    end
    return x
end

# Scan the real axis and bisect every sign change of z_n(x).
# This resolves the cluster of real centres accumulating at x = -2.
function scan_real_roots(n, step)
    roots = Float64[]
    prevx = -2.0
    prevf = orbit_real(prevx, n)
    x = prevx + step
    while x <= 0.25 + 1e-12
        f = orbit_real(x, n)
        if prevf == 0.0
            if verify_centre_real(prevx, n)
                push!(roots, prevx)
            end
        elseif prevf * f < 0
            a, b = prevx, x
            fa = prevf
            for _ in 1:200
                m = (a + b) / 2
                fm = orbit_real(m, n)
                if fa * fm <= 0
                    b = m
                else
                    a = m
                    fa = fm
                end
                if b - a < 1e-15
                    break
                end
            end
            r = polish_real((a + b) / 2, n)
            if verify_centre_real(r, n)
                push!(roots, r)
            end
        end
        prevx = x
        prevf = f
        x += step
    end
    return roots
end

function dedup(roots, tol)
    uniq = Complex{Float64}[]
    for r in roots
        if !(any(abs(r - q) < tol for q in uniq))
            push!(uniq, r)
        end
    end
    return uniq
end

function main()
    test_grid_order()
    n = 12

    found = search_patterns(n, 0.05)

    # Add all real centres from the real-axis scan.
    real_roots = scan_real_roots(n, 1e-6)
    for r in real_roots
        push!(found, Complex(r, 0.0))
    end

    centres = dedup(found, 1e-9)

    polished = Complex{Float64}[]
    for c in centres
        if abs(imag(c)) < 1e-9
            push!(polished, Complex(polish_real(real(c), n), 0.0))
        else
            push!(polished, polish_complex(c, n))
        end
    end
    centres = dedup(polished, 1e-9)

    for c in centres
        @assert verify_centre(c, n)
        if abs(imag(c)) < 1e-9
            @assert imag(c) == 0.0
        end
    end

    real_count = count(c -> imag(c) == 0.0, centres)

    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            @printf(io, "%.17f,%.17f\n", real(c), imag(c))
        end
    end
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n", length(centres), real_count)
    end
    println("centres: $(length(centres)), real: $real_count")
    return nothing
end

main()
