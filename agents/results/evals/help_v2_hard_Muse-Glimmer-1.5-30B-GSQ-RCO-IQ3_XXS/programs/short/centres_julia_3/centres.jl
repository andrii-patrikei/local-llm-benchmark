using Printf

# Evaluate F(c) = z_12(c) and F'(c) by iteration z -> z^2 + c,
# with derivative recurrence u -> 2*z*u + 1.  This avoids the
# enormous polynomial coefficients.
function evalF(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    u = 0.0 + 0.0im
    for k in 1:n
        u = 2 * z * u + 1
        z = z * z + c
        if abs(z) > 1e6
            return z, u, false
        end
    end
    return z, u, true
end

function newton(c0::ComplexF64, n::Int)
    c = c0
    for it in 1:60
        F, dF, ok = evalF(c, n)
        if !ok || abs(dF) < 1e-30
            return nothing
        end
        if abs(F) < 1e-15
            return c
        end
        step = F / dF
        if abs(step) < 1e-14
            return c
        end
        c -= step
        if abs(c) > 3.0
            return nothing
        end
    end
    F, dF, ok = evalF(c, n)
    if ok && abs(F) < 1e-10
        return c
    end
    return nothing
end

# Polish a known root with plain Newton until the step is < 1e-15.
function polish(c0::ComplexF64, n::Int)
    c = c0
    for it in 1:20
        F, dF, ok = evalF(c, n)
        if !ok || abs(dF) < 1e-30
            return c0
        end
        step = F / dF
        if abs(step) < 1e-15
            return c
        end
        c -= step
        if abs(c) > 3.0
            return c0
        end
    end
    return c
end

function exact_period(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for k in 1:n - 1
        z = z * z + c
        if abs(z) < 1e-9
            return false
        end
    end
    F, dF, ok = evalF(c, n)
    return ok && abs(F) < 1e-9
end

# Half-plane grid search (y >= 0); Newton may cross the real axis,
# and conjugates are added afterwards.
function run_grid(n::Int, step::Float64, offset::Float64)
    per_thread = [ComplexF64[] for _ in 1:16]
    maxix = round(Int, 2.0 / step)
    maxiy = round(Int, 2.0 / step)
    Threads.@threads for ix in -maxix:maxix
        for iy in 0:maxiy
            c0 = ComplexF64(ix * step + offset, iy * step + offset)
            r = newton(c0, n)
            if r !== nothing && exact_period(r, n)
                local_roots = per_thread[Threads.threadid()]
                if !any(abs(r - s) < 1e-8 for s in local_roots)
                    push!(local_roots, r)
                end
            end
        end
    end
    roots = vcat(per_thread...)
    uniq = ComplexF64[]
    for r in roots
        if !any(abs(r - s) < 1e-8 for s in uniq)
            push!(uniq, r)
        end
    end
    return uniq
end

function eval_real(c::Float64, n::Int)
    z = 0.0
    u = 0.0
    for k in 1:n
        u = 2 * z * u + 1
        z = z * z + c
        if abs(z) > 1e6
            return z, u, false
        end
    end
    return z, u, true
end

function newton_real(c0::Float64, n::Int)
    c = c0
    for it in 1:60
        F, dF, ok = eval_real(c, n)
        if !ok || abs(dF) < 1e-30
            return nothing
        end
        if abs(F) < 1e-15
            return c
        end
        step = F / dF
        if abs(step) < 1e-14
            return c
        end
        c -= step
        if abs(c) > 3.0
            return nothing
        end
    end
    F, dF, ok = eval_real(c, n)
    if ok && abs(F) < 1e-10
        return c
    end
    return nothing
end

function exact_real(c::Float64, n::Int)
    z = 0.0
    for k in 1:n - 1
        z = z * z + c
        if abs(z) < 1e-9
            return false
        end
    end
    z = z * z + c
    return abs(z) < 1e-9
end

# Fine one-dimensional search on the real axis.
function run_real(n::Int, step::Float64)
    roots = Float64[]
    for ix in -round(Int, 2.0 / step):round(Int, 0.25 / step)
        r = newton_real(ix * step, n)
        if r !== nothing && exact_real(r, n) && !any(abs(r - s) < 1e-8 for s in roots)
            push!(roots, r)
        end
    end
    return roots
end

function main()
    n = 12
    step = 0.00015625
    all_roots = ComplexF64[]
    for offset in (0.0, step / 2, step / 4)
        for r in run_grid(n, step, offset)
            if !any(abs(r - s) < 1e-8 for s in all_roots)
                push!(all_roots, r)
            end
        end
    end
    # Add conjugates of non-real roots.
    for r in copy(all_roots)
        if abs(imag(r)) > 1e-8 && !any(abs(conj(r) - s) < 1e-8 for s in all_roots)
            push!(all_roots, conj(r))
        end
    end
    # Fine real-axis search (the real roots are missed by the coarse
    # complex grid, because their basins on the axis are tiny).
    for r in run_real(n, 1e-5)
        c = ComplexF64(r, 0.0)
        if !any(abs(c - s) < 1e-8 for s in all_roots)
            push!(all_roots, c)
        end
    end
    # Polish every root and snap tiny imaginary parts to exactly zero.
    polished = ComplexF64[]
    for r in all_roots
        p = polish(r, n)
        if abs(imag(p)) < 1e-10
            p = ComplexF64(real(p), 0.0)
        end
        if !any(abs(p - s) < 1e-10 for s in polished)
            push!(polished, p)
        end
    end
    sort!(polished, by = x -> (imag(x), real(x)))
    # Final verification: every root must have exact period n.
    final_roots = filter(c -> exact_period(c, n), polished)
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in final_roots
            println(io, Printf.@sprintf("%.17f,%.17f", real(c), imag(c)))
        end
    end
    nreal = count(c -> imag(c) == 0.0, final_roots)
    open("results.json", "w") do io
        println(io, "{\"centres\": $(length(final_roots)), \"real\": $nreal}")
    end
    println("centres=$(length(final_roots)) real=$nreal")
end

main()
