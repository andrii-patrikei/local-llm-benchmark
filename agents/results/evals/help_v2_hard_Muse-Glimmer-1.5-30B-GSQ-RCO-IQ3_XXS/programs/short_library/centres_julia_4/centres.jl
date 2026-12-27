using Printf

const PERIOD = parse(Int, get(ENV, "PERIOD", "12"))
const CAP = 1.0e6

# Test Julia's column-major storage on a small 3 x 4 pattern:
# A[r, c] with r = 1..3 (rows), c = 1..4 (columns).
# Column-major means the first column is stored first.
function test_array_order()
    A = zeros(Float64, 3, 4)
    for c in 1:4
        for r in 1:3
            A[r, c] = 10 * c + r
        end
    end
    @assert size(A) == (3, 4)
    @assert A[1, 1] == 11 && A[3, 1] == 13
    @assert A[1, 4] == 41 && A[3, 4] == 43
    @assert A[2, 3] == 32
    # Linear (column-major) order: A[1,1], A[2,1], A[3,1], A[1,2], ...
    @assert vec(A)[1] == 11 && vec(A)[3] == 13 && vec(A)[4] == 21 && vec(A)[12] == 43
    return true
end

# Evaluate z_PERIOD and dz_PERIOD/dc for z0 = 0, z_{n} = z_{n-1}^2 + c.
function eval_f(c::ComplexF64)
    z = 0.0 + 0.0im
    w = 0.0 + 0.0im
    for _ in 1:PERIOD
        w = 2.0 * z * w + 1.0
        z = z * z + c
    end
    return z, w
end

# Capped version, only for winding-number evaluation on box boundaries.
# Scaling a huge iterate by a positive real number preserves its argument
# exactly, and the subsequent + c perturbation is negligible when |z| is
# huge, so the argument of the capped iterate is an accurate proxy.
function eval_f_capped(c::ComplexF64)
    z = 0.0 + 0.0im
    for _ in 1:PERIOD
        z = z * z + c
        if abs(z) > CAP
            z = CAP * z / abs(z)
        end
    end
    return z
end

# Signed angle change from value a to value b, in (-pi, pi].
function angle_change(a::ComplexF64, b::ComplexF64)
    return angle(b / a)
end

# Recursively subdivide a straight boundary segment until the two half
# segments each change the argument of f by < 0.1 rad, then sum.
function edge_winding(a::ComplexF64, b::ComplexF64, fa::ComplexF64, fb::ComplexF64, depth::Int)
    m = (a + b) / 2
    fm = eval_f_capped(m)
    d1 = angle_change(fa, fm)
    d2 = angle_change(fm, fb)
    if abs(d1) < 0.02 && abs(d2) < 0.02
        return d1 + d2
    end
    depth >= 60 && error("edge_winding: too deep")
    return edge_winding(a, m, fa, fm, depth + 1) + edge_winding(m, b, fm, fb, depth + 1)
end

function winding_number(x0::Float64, x1::Float64, y0::Float64, y1::Float64)
    corners = [complex(x0, y0), complex(x1, y0), complex(x1, y1), complex(x0, y1)]
    total = 0.0
    for i in 1:4
        a = corners[i]
        b = corners[i == 4 ? 1 : i + 1]
        total += edge_winding(a, b, eval_f_capped(a), eval_f_capped(b), 0)
    end
    n = round(Int, total / (2 * pi))
    # Sanity: the computed total should be very close to an integer.
    abs(total / (2 * pi) - n) > 1e-6 && error("winding_number: non-integer count $n")
    return n
end

function newton_complex(c::ComplexF64)
    for _ in 1:100
        z, w = eval_f(c)
        if abs(z) < 1e-14
            return c, true
        end
        if w == 0 || abs(z) > 1e8 || abs(c) > 5.0
            return c, false
        end
        delta = z / w
        c -= delta
        # Accept on step size: near c = -2 the derivative is ~1e6, so a
        # residual of ~1e-10 already means an error of ~1e-16.
        if abs(delta) < 1e-14
            return c, true
        end
    end
    z, _ = eval_f(c)
    return c, abs(z) < 1e-11
end

function newton_real(x::Float64)
    for _ in 1:100
        z = 0.0
        w = 0.0
        for _ in 1:PERIOD
            w = 2.0 * z * w + 1.0
            z = z * z + x
        end
        if abs(z) < 1e-14
            return x, true
        end
        if w == 0 || abs(z) > 1e8
            return x, false
        end
        delta = z / w
        x -= delta
        if abs(delta) < 1e-14
            return x, true
        end
    end
    z = 0.0
    for _ in 1:PERIOD
        z = z * z + x
    end
    return x, abs(z) < 1e-11
end

# True iff z1..z_{PERIOD-1} are all nonzero (exact period PERIOD).
function has_exact_period(c::ComplexF64)
    z = 0.0 + 0.0im
    for k in 1:(PERIOD - 1)
        z = z * z + c
        if abs(z) < 1e-8
            return false
        end
    end
    return true
end

function polish_root(c::ComplexF64)
    # Snap near-real roots to the real axis and polish in real arithmetic.
    if abs(imag(c)) < 1e-11
        xr, ok = newton_real(real(c))
        if ok
            return complex(xr, 0.0)
        end
    end
    return c
end

# Return a converged root of z_PERIOD = 0 (any period dividing PERIOD),
# or nothing. Exact-period filtering is done by the caller.
function try_from(c::ComplexF64)
    r, ok = newton_complex(c)
    if !ok
        return nothing
    end
    return polish_root(r)
end

function add_unique!(roots::Vector{ComplexF64}, c::ComplexF64)
    for r in roots
        if abs(r - c) < 1e-9
            return false
        end
    end
    push!(roots, c)
    return true
end

# Process one box: count roots by winding number, split if > 1.
function process_box(x0::Float64, x1::Float64, y0::Float64, y1::Float64, roots::Vector{ComplexF64})
    n = winding_number(x0, x1, y0, y1)
    if n == 0
        return
    end
    if n == 1
        starts = [complex((x0 + x1) / 2, (y0 + y1) / 2)]
        for ix in 0:2, iy in 0:2
            push!(starts, complex(x0 + (ix + 0.5) * (x1 - x0) / 3,
                                  y0 + (iy + 0.5) * (y1 - y0) / 3))
        end
        for ix in 0:4, iy in 0:4
            push!(starts, complex(x0 + (ix + 0.5) * (x1 - x0) / 5,
                                  y0 + (iy + 0.5) * (y1 - y0) / 5))
        end
        for s in starts
            r = try_from(s)
            # Accept only a root inside this box; a root outside belongs
            # to another box, so keep searching / split instead.
            if r !== nothing && x0 - 1e-9 <= real(r) <= x1 + 1e-9 &&
               y0 - 1e-9 <= imag(r) <= y1 + 1e-9
                if has_exact_period(r)
                    add_unique!(roots, r)
                end
                return  # sole root accounted for, whether exact period or not
            end
        end
        # Newton did not converge from inside this box: zoom in by splitting.
        if (x1 - x0) < 1e-7
            error("process_box: single root in tiny box ($x0,$x1,$y0,$y1) not found")
        end
        xm = (x0 + x1) / 2
        ym = (y0 + y1) / 2
        process_box(x0, xm, y0, ym, roots)
        process_box(xm, x1, y0, ym, roots)
        process_box(x0, xm, ym, y1, roots)
        process_box(xm, x1, ym, y1, roots)
        return
    end
    # n > 1: split into four quadrants (unless the box is already tiny).
    if (x1 - x0) < 1e-7
        # Last resort: dense grid of starts; collect every distinct root.
        seen = ComplexF64[]
        for ix in 0:9
            for iy in 0:9
                r = try_from(complex(x0 + (ix + 0.5) * (x1 - x0) / 10,
                                     y0 + (iy + 0.5) * (y1 - y0) / 10))
                if r !== nothing && x0 - 1e-9 <= real(r) <= x1 + 1e-9 &&
                   y0 - 1e-9 <= imag(r) <= y1 + 1e-9 &&
                   add_unique!(seen, r) && has_exact_period(r)
                    add_unique!(roots, r)
                end
            end
        end
        length(seen) == n || error("process_box: tiny box with $n roots, only found $(length(seen))")
        return
    end
    xm = (x0 + x1) / 2
    ym = (y0 + y1) / 2
    process_box(x0, xm, y0, ym, roots)
    process_box(xm, x1, y0, ym, roots)
    process_box(x0, xm, ym, y1, roots)
    process_box(xm, x1, ym, y1, roots)
end

function main()
    test_array_order()
    # All period-PERIOD centres lie in [-2, 2] x [-1.6, 1.6] (|c| <= 2).
    # Split the domain into a 4 x 4 grid and process the 16 boxes in parallel.
    # Generic (non-round) boundaries: round lines such as x = 0 or y = 0
    # pass through roots (e.g. c = 0), where the winding number is undefined.
    xs = [-2.0, -1.37, -0.41, 0.73, 2.0]        # column boundaries
    ys = [-1.6, -0.89, -0.13, 0.71, 1.6]        # row boundaries
    println(stderr, "initial winding sum: ",
            sum(winding_number(xs[c], xs[c + 1], ys[r], ys[r + 1]) for c in 1:4, r in 1:4))
    per_box = [ComplexF64[] for _ in 1:16]
    Threads.@threads for idx in 1:16
        # idx runs over the 4 x 4 grid, column-major: column first.
        col = (idx - 1) % 4 + 1
        row = (idx - 1) ÷ 4 + 1
        process_box(xs[col], xs[col + 1], ys[row], ys[row + 1], per_box[idx])
    end
    roots = ComplexF64[]
    for box_roots in per_box
        for c in box_roots
            add_unique!(roots, c)
        end
    end
    sort!(roots, by = c -> (real(c), imag(c)))
    println(stderr, "found $(length(roots)) centres of period $PERIOD")
    # Write centres.csv
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in roots
            y = imag(c) == 0.0 ? 0.0 : imag(c)
            println(io, @sprintf("%.17f,%.17f", real(c), y))
        end
    end
    n_real = count(c -> imag(c) == 0.0, roots)
    open("results.json", "w") do io
        println(io, "{\"centres\": $(length(roots)), \"real\": $n_real}")
    end
end

main()
