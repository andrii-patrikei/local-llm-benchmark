using Printf

const PERIOD = 12
const EXPECTED_PRIMITIVE = 2010
const BATCH_SIZE = 20000
const MAX_BATCHES = 200
const SEED = UInt64(0x123456789abcdef1)

# Small test of Julia array order: rows are first index, columns second.
# A 3 x 4 pattern with entry 10*row + column, checked explicitly.
function check_array_order()
    A = zeros(Float64, 3, 4)
    for r in 1:3
        for c in 1:4
            A[r, c] = 10.0 * r + c
        end
    end
    @assert A[1, 1] == 11.0
    @assert A[1, 4] == 14.0
    @assert A[2, 1] == 21.0
    @assert A[3, 4] == 34.0
    @assert size(A) == (3, 4)
    return true
end

# Murmur-style 64-bit finaliser, used to make starting vectors
# deterministic and independent of thread scheduling.
function hash64(x::UInt64)
    z = x
    z = xor(z, z >> 33)
    z *= UInt64(0xff51afd7ed558cc5)
    z = xor(z, z >> 33)
    z *= UInt64(0xc4ceb9fe1a85ec53)
    z = xor(z, z >> 33)
    return z
end

function pseudo_uniform(key::UInt64)
    h = hash64(key)
    # top 53 bits -> uniform in [0,1)
    return Float64(h >> 11) * (1.0 / 9007199254740992.0)
end

function start_vector(trial::UInt64, n::Int)
    v = Vector{ComplexF64}(undef, n - 1)
    for j in 1:(n - 1)
        key = xor(SEED, xor(trial * UInt64(0x9e3779b97f4a7c15),
                            UInt64(j) * UInt64(0xbf58476d1ce4e7b9)))
        u = pseudo_uniform(key)
        # independent second component from a different key
        key2 = xor(SEED, xor(trial * UInt64(0x9e3779b97f4a7c15),
                             UInt64(j + 1000) * UInt64(0xbf58476d1ce4e7b9)))
        w = pseudo_uniform(key2)
        v[j] = ComplexF64(2.0 * u - 1.0, 2.0 * w - 1.0)
    end
    return v
end

# Orbit system: unknowns v = [t, b1, ..., b_{n-2}] where
# t = w_{n-1}, b_k = w_{n-1-k}, c = -t^2, and
# b_k^2 - prev - t^2 = 0, with prev = t for k=1 and b_{k-1} otherwise,
# plus last equation b_{n-2} + t^2 = 0.
# This encodes w_{k+1} = w_k^2 + c for a cycle of length n through 0.
function sys_residual(v::Vector{ComplexF64}, n::Int)
    t = v[1]
    F = Vector{ComplexF64}(undef, n - 1)
    for k in 1:(n - 2)
        bk = v[k + 1]
        prev = (k == 1) ? t : v[k]
        F[k] = bk * bk - prev - t * t
    end
    F[n - 1] = v[n - 1] + t * t
    return F
end

function sys_jacobian(v::Vector{ComplexF64}, n::Int)
    m = n - 1
    J = zeros(ComplexF64, m, m)
    t = v[1]
    for k in 1:(n - 2)
        # row = equation k, column = variable
        J[k, 1] = -2.0 * t - (k == 1 ? 1.0 : 0.0)
        J[k, k + 1] = 2.0 * v[k + 1]
        if k > 1
            J[k, k] = -1.0
        end
    end
    J[n - 1, 1] = 2.0 * t
    J[n - 1, n - 1] = 1.0
    return J
end

function sys_newton(v0::Vector{ComplexF64}, n::Int, maxit::Int = 50)
    v = copy(v0)
    for _it in 1:maxit
        F = sys_residual(v, n)
        if maximum(abs.(F)) < 1.0e-14
            return v, true
        end
        J = sys_jacobian(v, n)
        delta = try
            -J \ F
        catch
            return v, false
        end
        if maximum(abs.(delta)) < 1.0e-15
            F2 = sys_residual(v, n)
            return v, maximum(abs.(F2)) < 1.0e-12
        end
        v .+= delta
        if maximum(abs.(v)) > 20.0
            return v, false
        end
    end
    F = sys_residual(v, n)
    return v, maximum(abs.(F)) < 1.0e-12
end

# Extra Newton iterations from an already converged vector,
# to push the centre to near machine precision.
function polish_vector(v0::Vector{ComplexF64}, n::Int)
    v = copy(v0)
    for _it in 1:10
        F = sys_residual(v, n)
        if maximum(abs.(F)) < 1.0e-15
            break
        end
        J = sys_jacobian(v, n)
        delta = try
            -J \ F
        catch
            break
        end
        if maximum(abs.(delta)) > 1.0e-8
            # not a tiny correction: do not trust this step
            break
        end
        v .+= delta
        if maximum(abs.(delta)) < 1.0e-16
            break
        end
    end
    return v
end

function centre_from_vector(v::Vector{ComplexF64})
    return -v[1] * v[1]
end

function is_primitive(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    for k in 1:(n - 1)
        z = z * z + c
        if abs(z) < 1.0e-9
            return false
        end
    end
    return true
end

function count_primitive(cs::Vector{ComplexF64}, n::Int)
    cnt = 0
    for c in cs
        if is_primitive(c, n)
            cnt += 1
        end
    end
    return cnt
end

# Deduplicate a list of centres within 1e-9. Sorting by real part
# first means a duplicate can only be among kept points whose real
# part is within 1e-9 of the current point; a sliding window over
# those kept points (which may be separated by conjugate roots with
# essentially the same real part) is therefore sufficient.
function dedup_sorted(cs_in::Vector{ComplexF64}, vs_in::Vector{Vector{ComplexF64}})
    order = sortperm(cs_in, by = c -> (real(c), imag(c)))
    uniq_cs = ComplexF64[]
    uniq_vs = Vector{ComplexF64}[]
    window = ComplexF64[]
    for idx in order
        c = cs_in[idx]
        while !isempty(window) && real(window[1]) < real(c) - 1.0e-9
            popfirst!(window)
        end
        duplicate = false
        for w in window
            if abs(c - w) < 1.0e-9
                duplicate = true
                break
            end
        end
        if !duplicate
            push!(uniq_cs, c)
            push!(uniq_vs, vs_in[idx])
            push!(window, c)
        end
    end
    return uniq_cs, uniq_vs
end

function merge_batch(found_cs::Vector{ComplexF64}, found_vs::Vector{Vector{ComplexF64}},
                     batch_cs::Vector{ComplexF64}, batch_vs::Vector{Vector{ComplexF64}})
    combined_cs = vcat(found_cs, batch_cs)
    combined_vs = vcat(found_vs, batch_vs)
    return dedup_sorted(combined_cs, combined_vs)
end

function run_batch(first_trial::UInt64, batch_size::Int, n::Int)
    batch_cs = Vector{ComplexF64}(undef, batch_size)
    batch_vs = Vector{Vector{ComplexF64}}(undef, batch_size)
    ok_flags = Vector{Bool}(undef, batch_size)
    Threads.@threads for idx in 1:batch_size
        trial = first_trial + UInt64(idx - 1)
        v0 = start_vector(trial, n)
        v, ok = sys_newton(v0, n)
        ok_flags[idx] = ok
        if ok
            batch_vs[idx] = v
            batch_cs[idx] = centre_from_vector(v)
        end
    end
    # collect only successful trials, in trial order (deterministic)
    cs = ComplexF64[]
    vs = Vector{ComplexF64}[]
    for idx in 1:batch_size
        if ok_flags[idx]
            push!(cs, batch_cs[idx])
            push!(vs, batch_vs[idx])
        end
    end
    return cs, vs
end

function main()
    check_array_order()
    found_cs = ComplexF64[]
    found_vs = Vector{ComplexF64}[]
    trials_done = 0
    for batch in 1:MAX_BATCHES
        first_trial = UInt64(trials_done + 1)
        batch_cs, batch_vs = run_batch(first_trial, BATCH_SIZE, PERIOD)
        found_cs, found_vs = merge_batch(found_cs, found_vs, batch_cs, batch_vs)
        trials_done += BATCH_SIZE
        prim = count_primitive(found_cs, PERIOD)
        println("batch $batch: trials=$trials_done total=$(length(found_cs)) primitive=$prim")
        if prim == EXPECTED_PRIMITIVE
            break
        end
    end
    if count_primitive(found_cs, PERIOD) != EXPECTED_PRIMITIVE
        println("ERROR: found only $(count_primitive(found_cs, PERIOD)) primitive centres")
    end

    # Polish every distinct representative, then recompute centres.
    polished = ComplexF64[]
    for v in found_vs
        vp = polish_vector(v, PERIOD)
        push!(polished, centre_from_vector(vp))
    end
    # Keep only primitive centres, sorted by (real, imag).
    prim_cs = ComplexF64[]
    for c in polished
        if is_primitive(c, PERIOD)
            push!(prim_cs, c)
        end
    end
    sort!(prim_cs, by = c -> (real(c), imag(c)))

    real_count = 0
    for c in prim_cs
        if abs(imag(c)) < 1.0e-9
            real_count += 1
        end
    end

    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in prim_cs
            x = real(c)
            y = imag(c)
            if abs(y) < 1.0e-9
                y = 0.0
            end
            @printf(io, "%.17f,%.17f\n", x, y)
        end
    end

    open("results.json", "w") do io
        @printf(io, "{\"centres\": %d, \"real\": %d}\n", length(prim_cs), real_count)
    end
    println("wrote centres.csv with $(length(prim_cs)) centres, $real_count real, after $trials_done trials")
    return nothing
end

main()
