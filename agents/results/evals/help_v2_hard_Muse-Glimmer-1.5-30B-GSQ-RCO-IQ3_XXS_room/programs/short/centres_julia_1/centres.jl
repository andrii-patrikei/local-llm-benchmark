using Printf

function eval_pd(c::ComplexF64)
    z = zero(ComplexF64)
    dz = zero(ComplexF64)
    for _ in 1:12
        dz = 2 * z * dz + 1
        z = z * z + c
    end
    return z, dz
end

function bounded12(c::ComplexF64)
    z = zero(ComplexF64)
    for _ in 1:12
        z = z * z + c
        if abs(z) > 2.0
            return false
        end
    end
    return true
end

function newton_refine(c0::ComplexF64, maxit::Int=100)
    c = c0
    for _ in 1:maxit
        P, PD = eval_pd(c)
        if abs(P) < 1e-14
            return c, true
        end
        if !isfinite(P) || !isfinite(PD) || PD == 0
            return c, false
        end
        step = P / PD
        cand = c - step
        Pc, _ = eval_pd(cand)
        # backtracking: halve step while residual does not improve
        tries = 0
        while tries < 12 && isfinite(Pc) && abs(Pc) >= abs(P)
            step *= 0.5
            cand = c - step
            Pc, _ = eval_pd(cand)
            tries += 1
        end
        if !isfinite(Pc)
            return c, false
        end
        c = cand
        if abs(step) < 1e-14
            return c, abs(Pc) < 1e-11
        end
    end
    P, _ = eval_pd(c)
    return c, abs(P) < 1e-11
end

function is_primitive(c::ComplexF64)
    z = zero(ComplexF64)
    for _ in 1:11
        z = z * z + c
        if abs(z) < 1e-9
            return false
        end
    end
    return true
end

# Small 3 x 4 pattern test for column-major storage.
function test_column_order()
    M = zeros(Float64, 3, 4)
    for j in 1:4, i in 1:3
        M[i, j] = 10 * i + j
    end
    # first index varies fastest in memory (column-major)
    @assert M[1, 1] == 11 && M[2, 1] == 21 && M[3, 1] == 31
    @assert M[1, 2] == 12 && M[3, 4] == 34
    @assert vec(M) == [11, 21, 31, 12, 22, 32, 13, 23, 33, 14, 24, 34]
    return true
end

function grid_pass(h::Float64, ox::Float64, oy::Float64)
    xs = collect(range(-2.0 + ox, 1.0, step=h))
    ys = collect(range(-1.6 + oy, 1.6, step=h))
    nx = length(xs); ny = length(ys)
    # A[i,j] with i over xs (fastest), j over ys
    A = Matrix{ComplexF64}(undef, nx, ny)
    for j in 1:ny, i in 1:nx
        A[i, j] = xs[i] + im * ys[j]
    end
    by_column = Vector{Vector{ComplexF64}}(undef, ny)
    Threads.@threads for j in 1:ny
        out = ComplexF64[]
        for i in 1:nx
            c0 = A[i, j]
            c, ok = newton_refine(c0)
            if ok
                P, _ = eval_pd(c)
                if abs(P) < 1e-11 && is_primitive(c)
                    push!(out, c)
                end
            end
        end
        by_column[j] = out
    end
    roots = ComplexF64[]
    for v in by_column
        append!(roots, v)
    end
    return roots
end

function dedup(roots::Vector{ComplexF64})
    sort!(roots, by = c -> (real(c), imag(c)))
    uniq = ComplexF64[]
    for c in roots
        duplicate = false
        # Only recent uniques can be within 1e-7 in real part (sorted order).
        for k in length(uniq):-1:1
            if real(c) - real(uniq[k]) > 1e-7
                break
            end
            if abs(c - uniq[k]) <= 1e-7
                duplicate = true
                break
            end
        end
        if !duplicate
            push!(uniq, c)
        end
    end
    return uniq
end

function main()
    test_column_order()
    roots = grid_pass(0.001, 0.0, 0.0)
    uniq = dedup(roots)
    # refine each unique root once more
    refined = ComplexF64[]
    for c in uniq
        c2, ok = newton_refine(c)
        if ok
            P, _ = eval_pd(c2)
            if abs(P) < 1e-12 && is_primitive(c2)
                push!(refined, c2)
            end
        end
    end
    uniq = dedup(refined)
    if length(uniq) < 2018
        # offset grid pass to catch bulbs missed by alignment
        roots2 = grid_pass(0.001, 0.0005, 0.0005)
        uniq = dedup(vcat(uniq, roots2))
        refined = ComplexF64[]
        for c in uniq
            c2, ok = newton_refine(c)
            if ok
                P, _ = eval_pd(c2)
                if abs(P) < 1e-12 && is_primitive(c2)
                    push!(refined, c2)
                end
            end
        end
        uniq = dedup(refined)
    end
    # exact zero on real axis
    out = ComplexF64[]
    for c in uniq
        if abs(imag(c)) < 1e-12
            push!(out, ComplexF64(real(c), 0.0))
        else
            push!(out, c)
        end
    end
    sort!(out, by = c -> (real(c), imag(c)))
    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in out
            @printf(io, "%.15f,%.15f\n", real(c), imag(c))
        end
    end
    nreal = count(c -> imag(c) == 0.0, out)
    json = "{\"centres\": $(length(out)), \"real\": $nreal}"
    write("results.json", json)
    println("centres=$(length(out)) real=$nreal")
end

main()
