using Printf

# ---------- helpers: grid position ----------
# Node k (0-based) in a grid with `ncols` columns: row = div(k, ncols), col = rem(k, ncols).
function grid_position(k::Int, ncols::Int)
    return (div(k, ncols), rem(k, ncols))
end

# Small-pattern test (3 rows x 4 columns): verify row/col order before training.
function test_grid_pattern()
    # 3 rows, 4 columns => 12 nodes, row = k div 4, col = k mod 4
    expected = [(0,0),(0,1),(0,2),(0,3),
                (1,0),(1,1),(1,2),(1,3),
                (2,0),(2,1),(2,2),(2,3)]
    for k in 0:11
        @assert grid_position(k, 4) == expected[k+1] "grid pattern failed at k=$k"
    end
    # Also check the real map dimensions: 8 rows x 5 columns
    @assert grid_position(0, 5) == (0, 0)
    @assert grid_position(4, 5) == (0, 4)
    @assert grid_position(5, 5) == (1, 0)
    @assert grid_position(39, 5) == (7, 4)
    println("grid pattern test (3x4 and 8x5) passed")
end

# ---------- parsing ----------
function read_iris(path)
    lines = readlines(path)
    n = length(lines) - 1
    X = Array{Float64}(undef, n, 4)
    species = Array{String}(undef, n)
    for i in 1:n
        parts = split(lines[i+1], ',')
        for d in 1:4
            X[i, d] = parse(Float64, parts[d])
        end
        species[i] = replace(parts[5], '"' => "")
    end
    return X, species
end

function read_int_column(path)
    lines = readlines(path)
    vals = Int[]
    for i in 2:length(lines)
        push!(vals, parse(Int, strip(lines[i])))
    end
    return vals
end

# ---------- z-score ----------
function zscore(X::Matrix{Float64})
    n = size(X, 1)
    Z = similar(X)
    for d in 1:size(X, 2)
        mean = 0.0
        for i in 1:n
            mean += X[i, d]
        end
        mean /= n
        var = 0.0
        for i in 1:n
            var += (X[i, d] - mean)^2
        end
        var /= n   # divide by n, not n-1
        sd = sqrt(var)
        for i in 1:n
            Z[i, d] = (X[i, d] - mean) / sd
        end
    end
    return Z
end

# ---------- BMU ----------
function find_bmu_simple(W, x)
    best_k = 1
    best_dist = Inf
    for k in 1:size(W, 1)
        dist = 0.0
        for d in 1:4
            diff = x[d] - W[k, d]
            dist += diff * diff
        end
        if dist < best_dist   # strict: ties keep lower number
            best_dist = dist
            best_k = k
        end
    end
    return best_k, best_dist
end

# ---------- simple training ----------
function train_simple(Z, start_idx, order, nrows, ncols)
    W = Array{Float64}(undef, 40, 4)
    for k in 0:39
        flower = start_idx[k+1] + 1  # 0-based -> 1-based
        for d in 1:4
            W[k+1, d] = Z[flower, d]
        end
    end
    for t in 0:9999
        x = Z[order[t+1] + 1, :]  # row vector view
        b, _ = find_bmu_simple(W, x)
        brow, bcol = grid_position(b - 1, ncols)
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3 * (0.5 / 3)^(t / 9999)
        denom = 2 * sigma * sigma
        for k in 1:40
            row, col = grid_position(k - 1, ncols)
            d2 = (row - brow)^2 + (col - bcol)^2
            factor = alpha * exp(-d2 / denom)
            for d in 1:4
                W[k, d] = W[k, d] + factor * (x[d] - W[k, d])
            end
        end
    end
    return W
end

# ---------- fast training ----------
# Precompute row/col arrays and the 40x40 squared grid-distance matrix,
# precompute alpha/sigma per step, use @inbounds loops. Arithmetic order
# for the update is kept identical to the simple version.
function train_fast(Z, start_idx, order, nrows, ncols)
    W = Array{Float64}(undef, 40, 4)
    for k in 0:39
        flower = start_idx[k+1] + 1
        for d in 1:4
            W[k+1, d] = Z[flower, d]
        end
    end
    rows = Vector{Int}(undef, 40)
    cols = Vector{Int}(undef, 40)
    for k in 0:39
        r, c = grid_position(k, ncols)
        rows[k+1] = r
        cols[k+1] = c
    end
    d2mat = Array{Float64}(undef, 40, 40)  # d2mat[b, k]
    for b in 1:40
        for k in 1:40
            dr = rows[k] - rows[b]
            dc = cols[k] - cols[b]
            d2mat[b, k] = Float64(dr * dr + dc * dc)
        end
    end
    alphas = Array{Float64}(undef, 10000)
    sigmas = Array{Float64}(undef, 10000)
    for t in 0:9999
        alphas[t+1] = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigmas[t+1] = 3 * (0.5 / 3)^(t / 9999)
    end
    for t in 1:10000
        xi = order[t] + 1
        x1 = Z[xi, 1]; x2 = Z[xi, 2]; x3 = Z[xi, 3]; x4 = Z[xi, 4]
        # BMU
        best_k = 1
        best_dist = Inf
        for k in 1:40
            diff1 = x1 - W[k, 1]; diff2 = x2 - W[k, 2]
            diff3 = x3 - W[k, 3]; diff4 = x4 - W[k, 4]
            dist = diff1*diff1 + diff2*diff2 + diff3*diff3 + diff4*diff4
            if dist < best_dist
                best_dist = dist
                best_k = k
            end
        end
        alpha = alphas[t]
        denom = 2 * sigmas[t] * sigmas[t]
        for k in 1:40
            factor = alpha * exp(-d2mat[best_k, k] / denom)
            @inbounds W[k, 1] = W[k, 1] + factor * (x1 - W[k, 1])
            @inbounds W[k, 2] = W[k, 2] + factor * (x2 - W[k, 2])
            @inbounds W[k, 3] = W[k, 3] + factor * (x3 - W[k, 3])
            @inbounds W[k, 4] = W[k, 4] + factor * (x4 - W[k, 4])
        end
    end
    return W
end

# ---------- metrics ----------
function compute_metrics(W, Z, species)
    n = size(Z, 1)
    nodes = Vector{Int}(undef, n)   # 0-based
    qe_sum = 0.0
    te_count = 0
    for i in 1:n
        # best and second best
        best_k = 1; best_dist = Inf
        second_k = 0; second_dist = Inf
        for k in 1:40
            dist = 0.0
            for d in 1:4
                diff = Z[i, d] - W[k, d]
                dist += diff * diff
            end
            if dist < best_dist
                second_dist = best_dist; second_k = best_k
                best_dist = dist; best_k = k
            elseif dist < second_dist
                second_dist = dist; second_k = k
            end
        end
        nodes[i] = best_k - 1
        qe_sum += sqrt(best_dist)
        brow, bcol = grid_position(best_k - 1, 5)
        srow, scol = grid_position(second_k - 1, 5)
        if !(abs(brow - srow) <= 1 && abs(bcol - scol) <= 1)
            te_count += 1
        end
    end
    qe = qe_sum / n
    te = te_count / n
    nodes_used = length(Set(nodes))
    # purity: per node, majority species count
    correct = 0
    for k in 0:39
        counts = Dict{String, Int}()
        for i in 1:n
            if nodes[i] == k
                counts[species[i]] = get(counts, species[i], 0) + 1
            end
        end
        if !isempty(counts)
            correct += maximum(values(counts))
        end
    end
    purity = correct / n
    return qe, te, nodes_used, purity, nodes
end

function main()
    test_grid_pattern()
    X, species = read_iris("iris.csv")
    start_idx = read_int_column("start.csv")
    order = read_int_column("order.csv")
    @assert length(start_idx) == 40
    @assert length(order) == 10000
    @assert size(X, 1) == 150 && size(X, 2) == 4
    Z = zscore(X)

    W_simple = train_simple(Z, start_idx, order, 8, 5)
    W_fast = train_fast(Z, start_idx, order, 8, 5)

    max_diff = 0.0
    for k in 1:40
        for d in 1:4
            max_diff = max(max_diff, abs(W_simple[k, d] - W_fast[k, d]))
        end
    end
    println("max_diff between simple and fast: $max_diff")

    # Use the fast weights as final weights (they agree to within max_diff).
    W = W_fast
    qe, te, nodes_used, purity, nodes = compute_metrics(W, Z, species)
    println("qe=$qe te=$te nodes_used=$nodes_used purity=$purity")

    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:39
            row, col = grid_position(k, 5)
            println(io, "$(k),$(row),$(col),$(@sprintf("%.17g", W[k+1,1])),$(@sprintf("%.17g", W[k+1,2])),$(@sprintf("%.17g", W[k+1,3])),$(@sprintf("%.17g", W[k+1,4]))")
        end
    end
    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for i in 1:150
            println(io, "$(i-1),$(nodes[i])")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"qe\": $(@sprintf("%.17g", qe)), \"te\": $(@sprintf("%.17g", te)), \"nodes_used\": $nodes_used, \"purity\": $(@sprintf("%.17g", purity)), \"max_diff\": $(@sprintf("%.17g", max_diff))}")
    end
end

main()
