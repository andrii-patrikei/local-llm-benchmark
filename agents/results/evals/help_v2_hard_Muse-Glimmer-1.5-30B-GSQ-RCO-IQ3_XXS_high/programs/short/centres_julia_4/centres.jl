using Random
using Printf

# Evaluate z_n and its derivative w_n = dz_n/dc for z_0 = 0, z_{k+1} = z_k^2 + c.
function eval_fw(c::ComplexF64, n::Int)
    z = zero(ComplexF64)
    w = zero(ComplexF64)
    for _ in 1:n
        w = 2 * z * w + 1
        z = z * z + c
    end
    return z, w
end

# Fill zs[i], ws[i] for every xs[i].
function eval_fw_array!(xs::Vector{ComplexF64}, n::Int,
                        zs::Vector{ComplexF64}, ws::Vector{ComplexF64})
    for i in eachindex(xs)
        zs[i], ws[i] = eval_fw(xs[i], n)
    end
    return zs, ws
end

# D[j, i] = all_xs[j] - active_xs[i].
# The first index j runs down a column, which is contiguous in Julia's
# column-major storage, so the inner loop over j is cache friendly.
function build_diff!(D::Matrix{ComplexF64}, all_xs::Vector{ComplexF64},
                    active_xs::Vector{ComplexF64})
    for i in eachindex(active_xs)
        ai = active_xs[i]
        for j in eachindex(all_xs)
            D[j, i] = all_xs[j] - ai
        end
    end
    return D
end

# S[i] = sum_{j != skip[i]} 1 / (active_xs[i] - all_xs[j])
#      = - sum_{j != skip[i]} 1 / D[j, i].
# skip[i] is the position of active_xs[i] inside all_xs.
function compute_S!(S::AbstractVector{ComplexF64}, D::Matrix{ComplexF64},
                   skip::Vector{Int})
    na = length(skip)
    Threads.@threads for i in 1:na
        s = zero(ComplexF64)
        sk = skip[i]
        for j in 1:size(D, 1)
            if j != sk
                s += 1 / D[j, i]
            end
        end
        S[i] = -s
    end
    return S
end

# Small 3 x 4 test of row/column order: active has 3 entries, all has 4.
function test_array_order()
    active_xs = ComplexF64[10, 20, 30]
    all_xs = ComplexF64[0, 10, 20, 30]
    D = Matrix{ComplexF64}(undef, 4, 3)
    build_diff!(D, all_xs, active_xs)
    for i in 1:3, j in 1:4
        @assert D[j, i] == all_xs[j] - active_xs[i]
    end
    # S for active[1] = 10, skipping all[2] = 10:
    # 1/(10-0) + 1/(10-20) + 1/(10-30) = 1 - 1 - 0.05 = -0.05
    S = Vector{ComplexF64}(undef, 3)
    compute_S!(S, D, [2, 3, 4])
    @assert abs(S[1] - (-0.05)) < 1e-14
    @assert abs(S[2] - (1 / (20 - 0) + 1 / (20 - 10) + 1 / (20 - 30))) < 1e-14
    @assert abs(S[3] - (1 / (30 - 0) + 1 / (30 - 10) + 1 / (30 - 20))) < 1e-14
    println("array-order test passed (3 x 4)")
    return true
end

function circle_start(rng::AbstractRNG, radius::Float64)
    return radius * exp(im * 2 * pi * rand(rng))
end

# A starting point whose orbit stays bounded for 100 steps.
function bounded_start(rng::AbstractRNG)
    while true
        c = ComplexF64(rand(rng, -2.0, 1.0), rand(rng, -1.5, 1.5))
        z = zero(ComplexF64)
        escaped = false
        for _ in 1:100
            z = z * z + c
            if abs(z) > 2.5
                escaped = true
                break
            end
        end
        if !escaped
            return c
        end
    end
end

# Aberth iteration for all roots of z_n = 0, with freezing of converged
# approximations and restarts of non-finite / wild approximations.
function aberth_main(n::Int, radius::Float64, max_iter::Int, rng::AbstractRNG)
    N = 1 << (n - 1)
    xs = Vector{ComplexF64}(undef, N)
    for i in 0:(N - 1)
        xs[i + 1] = radius * exp(im * 2 * pi * i / N)
    end
    frozen = falses(N)
    zs = Vector{ComplexF64}(undef, N)
    ws = Vector{ComplexF64}(undef, N)
    D = Matrix{ComplexF64}(undef, N, N)
    S = Vector{ComplexF64}(undef, N)

    for iter in 1:max_iter
        active_idx = findall(!, frozen)
        if isempty(active_idx)
            break
        end
        eval_fw_array!(xs, n, zs, ws)

        # Restart non-finite approximations on the starting circle.
        bad_nonfinite = Int[]
        for idx in active_idx
            if !isfinite(real(zs[idx])) || !isfinite(imag(zs[idx])) ||
               !isfinite(real(ws[idx])) || !isfinite(imag(ws[idx]))
                push!(bad_nonfinite, idx)
            end
        end
        if !isempty(bad_nonfinite)
            for idx in bad_nonfinite
                xs[idx] = circle_start(rng, radius)
            end
            continue
        end

        na = length(active_idx)
        active_xs = xs[active_idx]
        ratio = Vector{ComplexF64}(undef, na)
        for k in 1:na
            ratio[k] = zs[active_idx[k]] / ws[active_idx[k]]
        end
        build_diff!(D, xs, active_xs)
        compute_S!(view(S, 1:na), D, active_idx)

        step = Vector{ComplexF64}(undef, na)
        x_new = Vector{ComplexF64}(undef, na)
        for k in 1:na
            step[k] = ratio[k] / (1 - ratio[k] * S[k])
            x_new[k] = active_xs[k] - step[k]
        end

        for k in 1:na
            idx = active_idx[k]
            if abs(step[k]) < 1e-12 && abs(zs[idx]) < 1e-8
                frozen[idx] = true
                xs[idx] = x_new[k]
            elseif abs(step[k]) > 1.0 || !isfinite(real(x_new[k])) ||
                   !isfinite(imag(x_new[k])) || abs(x_new[k]) > 3.5
                xs[idx] = circle_start(rng, radius)
            else
                xs[idx] = x_new[k]
            end
        end
        if iter % 200 == 0
            println("main iter $iter frozen $(count(frozen))/$N")
        end
    end
    return xs, frozen
end

# Aberth iteration for m still-missing roots, with the already-found
# roots held fixed. Starts are bounded-orbit points, which avoid the
# tiny Newton steps of escaping points.
function aberth_rescue(known::Vector{ComplexF64}, m::Int, n::Int,
                      max_iter::Int, rng::AbstractRNG)
    xs_rem = Vector{ComplexF64}(undef, m)
    for i in 1:m
        xs_rem[i] = bounded_start(rng)
    end
    frozen_local = falses(m)
    total = length(known) + m
    D = Matrix{ComplexF64}(undef, total, m)
    S = Vector{ComplexF64}(undef, m)

    for iter in 1:max_iter
        active_idx = findall(!, frozen_local)
        if isempty(active_idx)
            break
        end
        all_xs = vcat(known, xs_rem)
        zs = Vector{ComplexF64}(undef, total)
        ws = Vector{ComplexF64}(undef, total)
        eval_fw_array!(all_xs, n, zs, ws)

        bad_nonfinite = Int[]
        for k in active_idx
            idx = length(known) + k
            if !isfinite(real(zs[idx])) || !isfinite(imag(zs[idx])) ||
               !isfinite(real(ws[idx])) || !isfinite(imag(ws[idx]))
                push!(bad_nonfinite, k)
            end
        end
        if !isempty(bad_nonfinite)
            for k in bad_nonfinite
                xs_rem[k] = bounded_start(rng)
            end
            continue
        end

        na = length(active_idx)
        active_xs = xs_rem[active_idx]
        ratio = Vector{ComplexF64}(undef, na)
        for kk in 1:na
            ratio[kk] = zs[length(known) + active_idx[kk]] /
                        ws[length(known) + active_idx[kk]]
        end
        build_diff!(D, all_xs, active_xs)
        skip = length(known) .+ active_idx
        compute_S!(view(S, 1:na), D, skip)

        step = Vector{ComplexF64}(undef, na)
        x_new = Vector{ComplexF64}(undef, na)
        for kk in 1:na
            step[kk] = ratio[kk] / (1 - ratio[kk] * S[kk])
            x_new[kk] = active_xs[kk] - step[kk]
        end

        for kk in 1:na
            k = active_idx[kk]
            if abs(step[kk]) < 1e-12 &&
               abs(zs[length(known) + k]) < 1e-8
                frozen_local[k] = true
                xs_rem[k] = x_new[kk]
            elseif abs(step[kk]) > 1.0 || !isfinite(real(x_new[kk])) ||
                   !isfinite(imag(x_new[kk])) || abs(x_new[kk]) > 3.5
                xs_rem[k] = bounded_start(rng)
            else
                xs_rem[k] = x_new[kk]
            end
        end
    end
    return xs_rem[findall(frozen_local)]
end

# Plain Newton polishing of one root until the step is below 1e-15.
function polish(c::ComplexF64, n::Int)
    for _ in 1:30
        z, w = eval_fw(c, n)
        if w == 0
            break
        end
        step = z / w
        c -= step
        if abs(step) < 1e-15
            break
        end
    end
    return c
end

# True exactly when none of z_1, ..., z_{n-1} vanishes.
function is_primitive(c::ComplexF64, n::Int)
    z = zero(ComplexF64)
    for _ in 1:(n - 1)
        z = z * z + c
        if abs(z) < 1e-6
            return false
        end
    end
    return true
end

function main()
    test_array_order()
    rng = Random.MersenneTwister(12345)
    n = 12
    total_roots = 1 << (n - 1)  # 2048

    xs, frozen = aberth_main(n, 1.0, 3000, rng)
    known = xs[findall(frozen)]
    println("main finished with $(length(known)) frozen roots")

    cycle = 0
    while length(known) < total_roots
        cycle += 1
        if cycle > 30
            error("rescue cycles did not find all roots")
        end
        newly = aberth_rescue(known, total_roots - length(known), n, 1000, rng)
        added = 0
        for c in newly
            duplicate = false
            for old in known
                if abs(c - old) < 1e-8
                    duplicate = true
                    break
                end
            end
            if !duplicate
                push!(known, c)
                added += 1
            end
        end
        println("rescue cycle $cycle added $added, total $(length(known))")
    end
    @assert length(known) == total_roots
    for i in 1:length(known), j in (i + 1):length(known)
        @assert abs(known[i] - known[j]) > 1e-8
    end

    centres = ComplexF64[]
    for c0 in known
        c = polish(c0, n)
        if is_primitive(c, n)
            if abs(imag(c)) < 1e-9
                c = ComplexF64(real(c), 0.0)
            end
            push!(centres, c)
        end
    end

    # Verify: no duplicates, and every centre really gives z_12 = 0
    # with no earlier zero (checked inside is_primitive above).
    for i in 1:length(centres), j in (i + 1):length(centres)
        @assert abs(centres[i] - centres[j]) > 1e-8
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
    println("wrote $(length(centres)) centres, $real_count real")
    return nothing
end

main()
