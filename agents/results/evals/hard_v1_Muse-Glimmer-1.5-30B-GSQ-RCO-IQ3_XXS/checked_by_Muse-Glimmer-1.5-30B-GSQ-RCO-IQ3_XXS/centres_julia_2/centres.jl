using Printf

# Evaluate z_n and dz_n/dc for z0=0, z_{k}=z_{k-1}^2+c.
# Generic over Float64 / BigFloat. For Float64, cap huge magnitudes
# (preserving the argument) so the winding count does not overflow.
function eval_f_and_deriv(c, n)
    z = zero(c)
    dz = zero(c)
    for _ in 1:n
        dz = 2*z*dz + 1
        z = z*z + c
        if isa(c, ComplexF64) && abs(z) > 1e100
            z = 1e100 * (z / abs(z))
        end
    end
    return z, dz
end

function eval_f(c, n)
    z = zero(c)
    for _ in 1:n
        z = z*z + c
        if isa(c, ComplexF64) && abs(z) > 1e100
            z = 1e100 * (z / abs(z))
        end
    end
    return z
end

# Angle of f_N on the boundary, traversed counter-clockwise.
# Returns (winding number, ok) using adaptive doubling of the
# number of samples per edge until successive angle jumps are small.
function winding_count(x0, x1, y0, y1, N::Int, n::Int)
    # one edge: collect angles
    function edge_angles(xa, ya, xb, yb)
        ang = Vector{Float64}(undef, N + 1)
        for i in 0:N
            t = i / N
            c = ComplexF64(xa + (xb - xa) * t, ya + (yb - ya) * t)
            f = eval_f(c, n)
            ang[i + 1] = angle(f)
        end
        return ang
    end
    total = 0.0
    maxjump = 0.0
    for (xa, ya, xb, yb) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0))
        ang = edge_angles(xa, ya, xb, yb)
        for i in 1:N
            d = ang[i + 1] - ang[i]
            # wrap to (-pi, pi]
            while d > pi; d -= 2*pi; end
            while d <= -pi; d += 2*pi; end
            total += d
            if abs(d) > maxjump; maxjump = abs(d); end
        end
    end
    if maxjump > 0.5
        return -1, maxjump  # need refinement
    end
    cnt = round(Int, total / (2*pi))
    return cnt, maxjump
end

function count_roots(x0, x1, y0, y1, n::Int)
    N = 32
    prevcnt = -999
    while true
        cnt, maxjump = winding_count(x0, x1, y0, y1, N, n)
        if cnt >= 0 && maxjump <= 0.5 && cnt == prevcnt
            return cnt
        end
        prevcnt = cnt
        N *= 2
        if N > 262144
            return -1
        end
    end
end

# Newton in BigFloat for f_n(c)=0, starting from ComplexF64 guess.
function newton_big(c0::ComplexF64, n::Int)
    c = Complex{BigFloat}(c0)
    setprecision(BigFloat, 128)
    for iter in 1:60
        f, df = eval_f_and_deriv(c, n)
        if abs(f) < BigFloat("1e-30")
            return c, true
        end
        step = f / df
        c -= step
        if abs(step) < BigFloat("1e-18")
            # verify residual
            f2, _ = eval_f_and_deriv(c, n)
            if abs(f2) < BigFloat("1e-25")
                return c, true
            end
        end
    end
    f, _ = eval_f_and_deriv(c, n)
    return c, abs(f) < BigFloat("1e-20")
end

const NPER = 12
const ROOTS = Complex{BigFloat}[]

function process_rect(x0, x1, y0, y1)
    width = x1 - x0
    if width > 0.1
        xm = (x0 + x1) / 2 + 0.001 * width
        ym = (y0 + y1) / 2 + 0.001 * (y1 - y0)
        process_rect(x0, xm, y0, ym)
        process_rect(xm, x1, y0, ym)
        process_rect(x0, xm, ym, y1)
        process_rect(xm, x1, ym, y1)
        return
    end
    cnt = count_roots(x0, x1, y0, y1, NPER)
    if cnt == 0
        return
    end
    if cnt == 1
        starts = ComplexF64[
            ComplexF64((x0 + x1) / 2, (y0 + y1) / 2),
            ComplexF64(x0 + 0.25 * width, y0 + 0.25 * (y1 - y0)),
            ComplexF64(x1 - 0.25 * width, y0 + 0.25 * (y1 - y0)),
            ComplexF64(x0 + 0.25 * width, y1 - 0.25 * (y1 - y0)),
            ComplexF64(x1 - 0.25 * width, y1 - 0.25 * (y1 - y0)),
        ]
        for guess in starts
            root, ok = newton_big(guess, NPER)
            if ok && x0 < real(root) < x1 && y0 < imag(root) < y1
                push!(ROOTS, root)
                return
            end
        end
        # fall through to subdivision
    end
    if width < 0.005
        # harvest with a grid of Newton starts; if we collect cnt
        # distinct roots inside, this rectangle is done
        found = Complex{BigFloat}[]
        for ix in 0:3, iy in 0:3
            guess = ComplexF64(x0 + (ix + 0.5) * width / 4, y0 + (iy + 0.5) * (y1 - y0) / 4)
            root, ok = newton_big(guess, NPER)
            if ok && x0 < real(root) < x1 && y0 < imag(root) < y1
                if all(abs(root - r) > BigFloat("1e-9") for r in found)
                    push!(found, root)
                end
            end
        end
        append!(ROOTS, found)
        if cnt >= 0 && length(found) >= cnt
            return
        end
        if width < 1e-5
            return
        end
        # fall through to subdivision
    end
    # split at offset midpoint to avoid boundaries through typical
    # special values such as the real axis
    xm = (x0 + x1) / 2 + 0.001 * width
    ym = (y0 + y1) / 2 + 0.001 * (y1 - y0)
    process_rect(x0, xm, y0, ym)
    process_rect(xm, x1, y0, ym)
    process_rect(x0, xm, ym, y1)
    process_rect(xm, x1, ym, y1)
end

function main()
    # initial rectangle safely containing all centres (|c|<=2)
    process_rect(-2.2, 2.2, -2.2, 2.2)

    # deduplicate: merge any two roots within 1e-12 of each other
    sort!(ROOTS, by = z -> (real(z), imag(z)))
    uniq = Complex{BigFloat}[]
    for z in ROOTS
        if !any(abs(z - r) < BigFloat("1e-12") for r in uniq)
            push!(uniq, z)
        end
    end
    # filter out centres of smaller period: some z_k, 1<=k<12, is zero
    centres = Complex{BigFloat}[]
    for c in uniq
        z = zero(c)
        bad = false
        for k in 1:(NPER - 1)
            z = z * z + c
            if abs(z) < BigFloat("1e-9")
                bad = true
                break
            end
        end
        if !bad
            push!(centres, c)
        end
    end
    # snap tiny imaginary parts to exactly 0 for real-axis centres
    for i in eachindex(centres)
        if abs(imag(centres[i])) < BigFloat("1e-12")
            centres[i] = Complex{BigFloat}(real(centres[i]), BigFloat(0))
        end
    end

    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            if imag(c) == 0
                @printf(io, "%.17f,%.17f\n", Float64(real(c)), 0.0)
            else
                @printf(io, "%.17f,%.17f\n", Float64(real(c)), Float64(imag(c)))
            end
        end
    end
    nreal = count(c -> imag(c) == 0, centres)
    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n", length(centres), nreal)
    end
    println("found ", length(uniq), " roots of f12, ", length(centres), " period-12 centres, ", nreal, " real")
end

main()
