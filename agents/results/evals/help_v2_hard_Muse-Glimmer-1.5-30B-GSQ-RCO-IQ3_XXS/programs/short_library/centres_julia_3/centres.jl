using Printf

const NPER = 12

# Small 3x4 pattern: Julia fills arrays column by column.
# reshape(1:12, 3, 4) gives columns (1,2,3), (4,5,6), (7,8,9), (10,11,12).
function test_array_order()
    A = reshape(collect(1:12), 3, 4)
    @assert size(A) == (3, 4)
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 3] == 7 && A[2, 3] == 8 && A[3, 3] == 9
    @assert A[1, 4] == 10 && A[2, 4] == 11 && A[3, 4] == 12
    @assert A[2, 3] == 8
    return true
end

# z_n and derivative dz_n/dc, starting from z_0 = 0.
function iterate_fd(c::ComplexF64)
    z = zero(ComplexF64)
    zp = zero(ComplexF64)
    for _ in 1:NPER
        z, zp = z * z + c, 2 * z * zp + 1
    end
    return z, zp
end

# Overflow-safe f'(c)/f(c) for the argument-principle integral.
# Once |z| is huge, f'/f is essentially doubled each step (the +1 and +c
# terms are negligible relative to z^2).
function ratio_fd(c::ComplexF64)
    z = zero(ComplexF64)
    zp = zero(ComplexF64)
    for i in 1:NPER
        if abs(z) > 1e100
            w = z == 0 ? zero(ComplexF64) : zp / z
            for _ in i:NPER
                w = 2 * w
            end
            return w
        end
        z, zp = z * z + c, 2 * z * zp + 1
    end
    return z == 0 ? ComplexF64(Inf, 0) : zp / z
end

function simpson_val(fa, fm, fb, a, b)
    return (b - a) / 6 * (fa + 4 * fm + fb)
end

function adapt_edge(a, b, fa, fm, fb, tol, depth)
    m = (a + b) / 2
    lm = (a + m) / 2
    rm = (m + b) / 2
    flm = ratio_fd(lm)
    frm = ratio_fd(rm)
    left = simpson_val(fa, flm, fm, a, m)
    right = simpson_val(fm, frm, fb, m, b)
    whole = simpson_val(fa, fm, fb, a, b)
    if depth > 25 || abs(left + right - whole) <= tol
        return left + right + (left + right - whole) / 15
    end
    return adapt_edge(a, m, fa, flm, fm, tol / 2, depth + 1) +
           adapt_edge(m, b, fm, frm, fb, tol / 2, depth + 1)
end

function edge_integral(a, b)
    m = (a + b) / 2
    return adapt_edge(a, b, ratio_fd(a), ratio_fd(m), ratio_fd(b), 1e-9, 0)
end

# Number of roots of z_12 inside the rectangle, by the argument principle:
# (1/2*pi*i) * contour integral of f'/f.
function winding_count(x0, x1, y0, y1)
    corners = [complex(x0, y0), complex(x1, y0), complex(x1, y1), complex(x0, y1)]
    tot = zero(ComplexF64)
    for i in 1:4
        tot += edge_integral(corners[i], corners[mod1(i + 1, 4)])
    end
    return round(Int, imag(tot) / (2 * pi))
end

function newton_float(c0::ComplexF64)
    c = c0
    for _ in 1:50
        z, zp = iterate_fd(c)
        if zp == 0
            return nothing
        end
        dc = z / zp
        c -= dc
        if abs(dc) <= 1e-14
            return c
        end
    end
    z, _ = iterate_fd(c)
    return abs(z) < 1e-11 ? c : nothing
end

function process_box(x0, x1, y0, y1, depth)
    w = winding_count(x0, x1, y0, y1)
    if w == 0
        return ComplexF64[]
    end
    width = x1 - x0
    if w == 1 && width <= 0.02
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        r = newton_float(complex(cx, cy))
        if r !== nothing && x0 - 1e-9 <= real(r) <= x1 + 1e-9 &&
           y0 - 1e-9 <= imag(r) <= y1 + 1e-9
            return [r]
        end
        # Try a few starts inside the box before giving up on this box.
        starts = ComplexF64[]
        for fx in (0.25, 0.5, 0.75)
            for fy in (0.25, 0.5, 0.75)
                push!(starts, complex(x0 + fx * width, y0 + fy * width))
            end
        end
        for s in starts
            r = newton_float(s)
            if r !== nothing && x0 - 1e-9 <= real(r) <= x1 + 1e-9 &&
               y0 - 1e-9 <= imag(r) <= y1 + 1e-9
                return [r]
            end
        end
        if depth > 30
            return ComplexF64[]
        end
    end
    if depth > 30
        # Last resort: Newton from several starts; keep distinct results.
        found = ComplexF64[]
        for fx in (0.25, 0.5, 0.75)
            for fy in (0.25, 0.5, 0.75)
                r = newton_float(complex(x0 + fx * width, y0 + fy * width))
                if r !== nothing && all(abs(r - s) > 1e-9 for s in found)
                    push!(found, r)
                end
            end
        end
        return found
    end
    mx = (x0 + x1) / 2
    my = (y0 + y1) / 2
    out = ComplexF64[]
    for (a, b) in ((x0, mx), (mx, x1))
        for (cc, d) in ((y0, my), (my, y1))
            append!(out, process_box(a, b, cc, d, depth + 1))
        end
    end
    return out
end

# BigFloat Newton polish for a Float64 root.
function iterate_fd_big(c::Complex{BigFloat})
    z = zero(Complex{BigFloat})
    zp = zero(Complex{BigFloat})
    for _ in 1:NPER
        z, zp = z * z + c, 2 * z * zp + 1
    end
    return z, zp
end

function newton_big(c0::Complex{BigFloat})
    c = c0
    tol = BigFloat(10)^(-28)
    for _ in 1:30
        z, zp = iterate_fd_big(c)
        if zp == 0
            return nothing
        end
        dc = z / zp
        c -= dc
        if abs(dc) <= tol
            return c
        end
    end
    return c
end

function newton_big_real(x0::BigFloat)
    x = x0
    tol = BigFloat(10)^(-28)
    for _ in 1:30
        z = BigFloat(0)
        zp = BigFloat(0)
        for _ in 1:NPER
            z, zp = z * z + x, 2 * z * zp + 1
        end
        if zp == 0
            return nothing
        end
        dc = z / zp
        x -= dc
        if abs(dc) <= tol
            return x
        end
    end
    return x
end

# True if some z_k (1<=k<=11) vanishes, i.e. the root is not primitive period 12.
function has_early_zero(c::Complex{BigFloat})
    z = zero(Complex{BigFloat})
    for k in 1:11
        z = z * z + c
        if abs(z) < BigFloat(10)^(-20)
            return true
        end
    end
    return false
end

function main()
    test_array_order()
    setprecision(BigFloat, 80)
    roots = ComplexF64[]
    L = -2.17
    W = 4.3
    G = 4
    for i in 0:(G - 1)
        for j in 0:(G - 1)
            append!(roots, process_box(L + W * i / G, L + W * (i + 1) / G,
                                      L + W * j / G, L + W * (j + 1) / G, 0))
        end
    end
    # (raw roots should be 2048 distinct values)
    # Polish every root in BigFloat and keep only primitive period-12 centres.
    centres = Complex{BigFloat}[]
    for r in roots
        cb = newton_big(Complex{BigFloat}(BigFloat(real(r)), BigFloat(imag(r))))
        if cb !== nothing && !has_early_zero(cb)
            push!(centres, cb)
        end
    end
    # Deduplicate (within 1e-9) and sort for deterministic output.
    sort!(centres, by = c -> (real(c), imag(c)))
    uniq = Complex{BigFloat}[]
    for c in centres
        if isempty(uniq) || abs(c - uniq[end]) > BigFloat(10)^(-9)
            push!(uniq, c)
        end
    end
    centres = uniq
    # Snap roots on the real axis: re-polish in real arithmetic.
    realcount = 0
    for idx in eachindex(centres)
        c = centres[idx]
        if abs(imag(c)) < BigFloat(10)^(-9)
            xr = newton_big_real(real(c))
            if xr !== nothing
                centres[idx] = Complex{BigFloat}(xr, BigFloat(0))
                realcount += 1
            end
        end
    end
    open("centres.csv", "w") do io
        print(io, "x,y\n")
        for c in centres
            print(io, @sprintf("%.17f,%.17f", Float64(real(c)), Float64(imag(c))))
            print(io, "\n")
        end
    end
    open("results.json", "w") do io
        print(io, "{\"centres\": $(length(centres)), \"real\": $realcount}\n")
    end
    println("centres: ", length(centres), " real: ", realcount)
end

main()
