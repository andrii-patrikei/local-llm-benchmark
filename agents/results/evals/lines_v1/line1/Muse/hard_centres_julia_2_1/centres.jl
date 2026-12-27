using Printf

# Test column-major storage on a small 3 x 4 pattern.
function test_column_order()
    A = reshape(collect(1:12), 3, 4)
    @assert A[1, 1] == 1
    @assert A[2, 1] == 2
    @assert A[3, 1] == 3
    @assert A[1, 2] == 4
    @assert A[2, 2] == 5
    @assert A[3, 2] == 6
    @assert A[1, 3] == 7
    @assert A[3, 4] == 12
    return true
end

# P(c) = z_n with z_0 = 0, z_{k} = z_{k-1}^2 + c.
# Returns (P(c), P'(c)) computed by the iteration recurrences.
function eval_pd(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    for _ in 1:n
        dz = 2.0 * z * dz + 1.0
        z = z * z + c
    end
    return (z, dz)
end

# Scaled computation of P(c) / P'(c).
# Maintains z = 2^ze * zw and dz = 2^de * dw, normalising zw and dw
# into [1, 2) in magnitude after every step.  This keeps the
# computation finite even when the unscaled iterates overflow.
function newton_correction_scaled(c::ComplexF64, n::Int)
    zw = 0.0 + 0.0im
    ze = 0
    dw = 0.0 + 0.0im
    de = 0
    for _ in 1:n
        o_zw = zw
        o_ze = ze
        o_dw = dw
        o_de = de
        wr = o_zw * o_zw + (2 * o_ze < 200 ? c * (2.0^(-2 * o_ze)) : 0.0 + 0.0im)
        e_new = 2 * o_ze
        if wr != 0
            k = floor(Int, log2(abs(wr)))
            zw = wr / (2.0^k)
            ze = e_new + k
        else
            zw = 0.0 + 0.0im
            ze = e_new
        end
        ur = o_zw * o_dw + ((o_ze + o_de + 1) < 200 ? 2.0^(-(o_ze + o_de + 1)) : 0.0)
        de_new = o_ze + o_de + 1
        if ur != 0
            k = floor(Int, log2(abs(ur)))
            dw = ur / (2.0^k)
            de = de_new + k
        else
            dw = 0.0 + 0.0im
            de = de_new
        end
    end
    if zw == 0 || dw == 0
        return 0.0 + 0.0im
    end
    exp = ze - de
    if exp < -100 || exp > 100
        return 0.0 + 0.0im
    end
    return (2.0^exp) * (zw / dw)
end

# One sequential Aberth sweep over all current approximations.
# Updating in place (Gauss-Seidel style) is essential for convergence.
function aberth_sweep!(roots::Vector{ComplexF64}, n::Int)
    deg = length(roots)
    maxstep = 0.0
    for i in 1:deg
        ci = roots[i]
        w = newton_correction_scaled(ci, n)
        s = 0.0 + 0.0im
        for j in 1:deg
            if j != i
                s += 1.0 / (ci - roots[j])
            end
        end
        denom = 1.0 - w * s
        step = denom != 0 ? w / denom : w
        roots[i] = ci - step
        if abs(step) > maxstep
            maxstep = abs(step)
        end
    end
    return maxstep
end

# Find all roots of P_12 by sequential Aberth iteration.
function aberth_roots(n::Int)
    deg = 1 << (n - 1)
    roots = [1.0 * exp(2.0im * pi * (i + 0.5) / deg) for i in 1:deg]
    for _ in 1:3000
        maxstep = aberth_sweep!(roots, n)
        if maxstep < 1e-13
            break
        end
    end
    return roots
end

# Plain Newton polish of a single root using the unscaled iteration.
function polish_root(c::ComplexF64, n::Int)
    for _ in 1:50
        z, dz = eval_pd(c, n)
        if dz == 0
            break
        end
        step = z / dz
        c -= step
        if abs(step) < 1e-15
            break
        end
    end
    return c
end

# The iterates z_1, ..., z_{n-1} for the given c.
function iterates_before(c::ComplexF64, n::Int)
    vals = Vector{ComplexF64}(undef, n - 1)
    z = 0.0 + 0.0im
    for k in 1:(n - 1)
        z = z * z + c
        vals[k] = z
    end
    return vals
end

function main()
    test_column_order()
    n = 12
    roots = aberth_roots(n)
    polished = Vector{ComplexF64}(undef, length(roots))
    for i in 1:length(roots)
        polished[i] = polish_root(roots[i], n)
    end
    centres = ComplexF64[]
    for c in polished
        z12, _ = eval_pd(c, n)
        if abs(z12) > 1e-10
            error("unpolished root: residual $(abs(z12)) for $c")
        end
        vals = iterates_before(c, n)
        primitive = true
        for v in vals
            if abs(v) <= 1e-10
                primitive = false
                break
            end
        end
        if primitive
            push!(centres, c)
        end
    end
    # Snap values that are numerically on the real axis to exact zero.
    # Non-real centres have |Im(c)| far above this threshold.
    for i in 1:length(centres)
        if abs(imag(centres[i])) < 1e-12
            centres[i] = ComplexF64(real(centres[i]), 0.0)
        end
    end
    # De-duplicate, preserving order.
    seen = Set{ComplexF64}()
    unique_centres = ComplexF64[]
    for c in centres
        if !(c in seen)
            push!(seen, c)
            push!(unique_centres, c)
        end
    end
    open("centres.csv", "w") do io
        write(io, "x,y\n")
        for c in unique_centres
            if imag(c) == 0.0
                write(io, Printf.@sprintf("%.17f,%.17f\n", real(c), 0.0))
            else
                write(io, Printf.@sprintf("%.17f,%.17f\n", real(c), imag(c)))
            end
        end
    end
    real_count = 0
    for c in unique_centres
        if imag(c) == 0.0
            real_count += 1
        end
    end
    open("results.json", "w") do io
        write(io, "{\"centres\": $(length(unique_centres)), \"real\": $real_count}\n")
    end
    println("centres: $(length(unique_centres)), real: $real_count")
end

main()
