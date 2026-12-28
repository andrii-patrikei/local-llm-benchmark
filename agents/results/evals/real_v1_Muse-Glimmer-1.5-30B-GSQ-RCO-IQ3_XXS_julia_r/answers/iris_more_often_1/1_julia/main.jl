using Printf

function load_data(path)
    lines = readlines(path)
    # skip header
    X = Vector{Vector{Float64}}()
    species = String[]
    for line in lines[2:end]
        isempty(strip(line)) && continue
        parts = split(line, ',')
        vals = [parse(Float64, parts[i]) for i in 1:4]
        push!(X, vals)
        push!(species, strip(parts[5], '"'))
    end
    return X, species
end

function scale_data(X)
    n = length(X)
    d = 4
    means = zeros(d)
    for j in 1:d
        means[j] = sum(X[i][j] for i in 1:n) / n
    end
    sds = zeros(d)
    for j in 1:d
        ss = sum((X[i][j] - means[j])^2 for i in 1:n)
        sds[j] = sqrt(ss / (n - 1))
    end
    Xs = [Vector{Float64}(undef, d) for _ in 1:n]
    lows = Vector{Float64}(undef, d)
    highs = Vector{Float64}(undef, d)
    for j in 1:d
        lows[j] = Inf
        highs[j] = -Inf
        for i in 1:n
            v = (X[i][j] - means[j]) / sds[j]
            Xs[i][j] = v
            if v < lows[j]; lows[j] = v; end
            if v > highs[j]; highs[j] = v; end
        end
    end
    return Xs, lows, highs
end

function run_map(seed::Int, Xs, species, lows, highs, list_idx)
    # RNG state as Int64
    state = Int64(seed)
    function next_u()
        state = (Int64(1103515245) * state + Int64(12345)) % Int64(2^31)
        return Float64(state) / Float64(2^31)
    end
    # nodes 40 x 4
    W = Vector{Vector{Float64}}(undef, 40)
    for node in 0:39
        vec = Vector{Float64}(undef, 4)
        for j in 1:4
            u = next_u()
            vec[j] = lows[j] + u * (highs[j] - lows[j])
        end
        W[node+1] = vec
    end
    L = length(list_idx)
    for t in 0:9999
        u = next_u()
        idx = floor(Int, u * L) + 1  # 1-based Julia index into list_idx
        flower = Xs[list_idx[idx]]
        # winner
        best_node = 0
        best_dist2 = Inf
        for node in 0:39
            d2 = 0.0
            w = W[node+1]
            for j in 1:4
                diff = w[j] - flower[j]
                d2 += diff * diff
            end
            if d2 < best_dist2
                best_dist2 = d2
                best_node = node
            end
        end
        a = 0.5 - 0.49 * t / 9999
        s = 3 - 2.5 * t / 9999
        wr = div(best_node, 5)
        wc = best_node % 5
        for node in 0:39
            r = div(node, 5)
            c = node % 5
            dgrid = sqrt(Float64((r - wr)^2 + (c - wc)^2))
            h = exp(-dgrid^2 / (2 * s^2))
            coeff = a * h
            w = W[node+1]
            for j in 1:4
                w[j] += coeff * (flower[j] - w[j])
            end
        end
    end
    # final assignment
    counts = Dict{Int, Dict{String, Int}}()
    for node in 0:39
        counts[node] = Dict{String, Int}()
    end
    total_dist = 0.0
    for i in 1:length(Xs)
        flower = Xs[i]
        best_node = 0
        best_dist = Inf
        for node in 0:39
            d2 = 0.0
            w = W[node+1]
            for j in 1:4
                diff = w[j] - flower[j]
                d2 += diff * diff
            end
            if d2 < best_dist
                best_dist = d2
                best_node = node
            end
        end
        total_dist += sqrt(best_dist)
        sp = species[i]
        if !haskey(counts[best_node], sp)
            counts[best_node][sp] = 0
        end
        counts[best_node][sp] += 1
    end
    setosa_nodes = 0
    others_nodes = 0
    for node in 0:39
        cnt = counts[node]
        # find strictly maximal species
        best_sp = nothing
        best_c = 0
        tie = false
        # deterministic order doesn't matter for strict max check
        for (sp, c) in cnt
            if c > best_c
                best_c = c
                best_sp = sp
                tie = false
            elseif c == best_c
                tie = true
            end
        end
        if best_sp !== nothing && !tie && best_c > 0
            if best_sp == "setosa"
                setosa_nodes += 1
            else
                others_nodes += 1
            end
        end
    end
    qe = total_dist / length(Xs)
    return setosa_nodes, others_nodes, qe
end

function main()
    X, species = load_data("iris.csv")
    Xs, lows, highs = scale_data(X)
    listA = collect(1:length(Xs))
    setosa_idx = [i for i in 1:length(Xs) if species[i] == "setosa"]
    listB = vcat(listA, setosa_idx, setosa_idx, setosa_idx)
    @assert length(listA) == 150
    @assert length(listB) == 300
    @assert length(setosa_idx) == 50

    setosa_a = 0; others_a = 0; qe_a_sum = 0.0
    setosa_b = 0; others_b = 0; qe_b_sum = 0.0
    maps_with_more = 0
    for seed in 1:20
        sa, oa, qa = run_map(seed, Xs, species, lows, highs, listA)
        sb, ob, qb = run_map(seed, Xs, species, lows, highs, listB)
        println("seed $seed A: setosa=$sa others=$oa qe=$qa  B: setosa=$sb others=$ob qe=$qb")
        setosa_a += sa; others_a += oa; qe_a_sum += qa
        setosa_b += sb; others_b += ob; qe_b_sum += qb
        if sb > sa; maps_with_more += 1; end
    end
    qe_a = qe_a_sum / 20
    qe_b = qe_b_sum / 20
    json = """{"setosa_nodes_a": $setosa_a, "setosa_nodes_b": $setosa_b, "others_nodes_a": $others_a, "others_nodes_b": $others_b, "quantization_error_a": $qe_a, "quantization_error_b": $qe_b, "maps_with_more": $maps_with_more}"""
    # Use repr for floats to preserve full digits
    # Rebuild with Printf-like full representation via string interpolation above already uses default printing which is shortest round-trip.
    write("results.json", json)
    println(json)
end

main()
