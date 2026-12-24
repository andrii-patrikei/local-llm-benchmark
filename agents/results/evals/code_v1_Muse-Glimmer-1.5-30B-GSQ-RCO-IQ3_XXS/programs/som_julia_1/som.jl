# Self-organizing map (SOM) for Iris, double precision, standard library only.
# Layout: 8 rows x 5 columns, node k (0..39) at row = div(k, 5), col = mod(k, 5).
# Data matrix X is stored as X[flower+1, feature] (row = flower, col = feature),
# weights W as W[node+1, feature].  All loops are in functions.

using Printf

const NROWS = 8
const NCOLS = 5
const NNODES = NROWS * NCOLS          # 40
const NFEAT = 4
const NFLOWERS = 150
const NSTEPS = 10000

# --- Small-pattern orientation test (3 rows x 4 columns) -------------------
# Node numbering must go left-to-right, top-to-bottom: k = row*cols + col.
function test_grid_order()
    rows, cols = 3, 4
    for k in 0:(rows * cols - 1)
        r = div(k, cols)
        c = mod(k, cols)
        @assert 0 <= r < rows && 0 <= c < cols
        @assert r * cols + c == k
    end
    # Spot checks on the 3x4 pattern:
    @assert (div(0, cols), mod(0, cols)) == (0, 0)
    @assert (div(5, cols), mod(5, cols)) == (1, 1)
    @assert (div(11, cols), mod(11, cols)) == (2, 3)
    # Spot checks on the real 8x5 grid:
    @assert (div(39, NCOLS), mod(39, NCOLS)) == (7, 4)
    @assert (div(17, NCOLS), mod(17, NCOLS)) == (3, 2)
    return true
end

# --- Input parsing ----------------------------------------------------------
function strip_quotes(s)
    s = strip(s)
    if startswith(s, "\"") && endswith(s, "\"") && length(s) >= 2
        return s[2:end-1]
    end
    return s
end

function read_iris(path)
    lines = readlines(path)
    X = zeros(Float64, NFLOWERS, NFEAT)
    species = Vector{String}(undef, NFLOWERS)
    for i in 1:NFLOWERS
        parts = split(lines[i + 1], ',')
        for j in 1:NFEAT
            X[i, j] = parse(Float64, strip(parts[j]))
        end
        species[i] = strip_quotes(parts[5])
    end
    return X, species
end

function read_index_file(path)
    lines = readlines(path)
    vals = Int[]
    for i in 2:length(lines)
        push!(vals, parse(Int, strip(lines[i])))
    end
    return vals
end

# --- Z-score (divide by n, not n-1) ---------------------------------------
function zscore(X)
    n = size(X, 1)
    Z = similar(X)
    for j in 1:NFEAT
        mean_j = 0.0
        for i in 1:n
            mean_j += X[i, j]
        end
        mean_j /= n
        var_j = 0.0
        for i in 1:n
            d = X[i, j] - mean_j
            var_j += d * d
        end
        var_j /= n
        sd_j = sqrt(var_j)
        for i in 1:n
            Z[i, j] = (X[i, j] - mean_j) / sd_j
        end
    end
    return Z
end

# --- Best-node search (ties: lower node number) ----------------------------
function best_and_second(Z, W, flower)
    # flower is 1-based index into Z; returns 0-based best and second-best nodes.
    best = 0
    best_d2 = Inf
    second = -1
    second_d2 = Inf
    for k in 0:(NNODES - 1)
        d2 = 0.0
        for j in 1:NFEAT
            d = Z[flower, j] - W[k + 1, j]
            d2 += d * d
        end
        if d2 < best_d2
            second = best
            second_d2 = best_d2
            best = k
            best_d2 = d2
        elseif d2 < second_d2
            second = k
            second_d2 = d2
        end
    end
    return best, second, best_d2
end

function best_node(Z, W, flower)
    best, _, _ = best_and_second(Z, W, flower)
    return best
end

# --- Simple training: plain loops ------------------------------------------
function train_simple(Z, start_idx)
    W = zeros(Float64, NNODES, NFEAT)
    for k in 0:(NNODES - 1)
        f = start_idx[k + 1] + 1          # 0-based flower -> 1-based row
        for j in 1:NFEAT
            W[k + 1, j] = Z[f, j]
        end
    end
    order = read_index_file("order.csv")
    for t in 0:(NSTEPS - 1)
        x_idx = order[t + 1] + 1
        b = best_node(Z, W, x_idx)
        brow = div(b, NCOLS)
        bcol = mod(b, NCOLS)
        frac = t / 9999
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        for k in 0:(NNODES - 1)
            krow = div(k, NCOLS)
            kcol = mod(k, NCOLS)
            d2 = (krow - brow)^2 + (kcol - bcol)^2
            factor = alpha * exp(-d2 / (2.0 * sigma^2))
            for j in 1:NFEAT
                W[k + 1, j] += factor * (Z[x_idx, j] - W[k + 1, j])
            end
        end
    end
    return W
end

# --- Fast training: precomputed coordinates and squared grid distances -----
function train_fast(Z, start_idx)
    W = zeros(Float64, NNODES, NFEAT)
    for k in 0:(NNODES - 1)
        f = start_idx[k + 1] + 1
        for j in 1:NFEAT
            W[k + 1, j] = Z[f, j]
        end
    end
    order = read_index_file("order.csv")
    # Precompute row/col of every node and d2 between every pair of nodes.
    rows = Vector{Int}(undef, NNODES)
    cols = Vector{Int}(undef, NNODES)
    for k in 0:(NNODES - 1)
        rows[k + 1] = div(k, NCOLS)
        cols[k + 1] = mod(k, NCOLS)
    end
    d2mat = zeros(Float64, NNODES, NNODES)   # d2mat[k+1, b+1]
    for k in 0:(NNODES - 1)
        for b in 0:(NNODES - 1)
            d2mat[k + 1, b + 1] = Float64((rows[k + 1] - rows[b + 1])^2 +
                                         (cols[k + 1] - cols[b + 1])^2)
        end
    end
    # Local aliases for speed.
    for t in 0:(NSTEPS - 1)
        x_idx = order[t + 1] + 1
        # Best node: single pass, strict < keeps the lower node on ties.
        b = 0
        best_d2 = Inf
        for k in 0:(NNODES - 1)
            d2 = 0.0
            for j in 1:NFEAT
                d = Z[x_idx, j] - W[k + 1, j]
                d2 += d * d
            end
            if d2 < best_d2
                best_d2 = d2
                b = k
            end
        end
        frac = t / 9999
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        denom = 2.0 * sigma^2
        for k in 0:(NNODES - 1)
            factor = alpha * exp(-d2mat[k + 1, b + 1] / denom)
            for j in 1:NFEAT
                W[k + 1, j] += factor * (Z[x_idx, j] - W[k + 1, j])
            end
        end
    end
    return W
end

# --- Metrics ---------------------------------------------------------------
function compute_metrics(Z, W, species)
    nodes = Vector{Int}(undef, NFLOWERS)
    qe_sum = 0.0
    te_count = 0
    for f in 1:NFLOWERS
        b, s, d2 = best_and_second(Z, W, f)
        nodes[f] = b
        qe_sum += sqrt(d2)
        if abs((div(b, NCOLS)) - (div(s, NCOLS))) > 1 ||
           abs((mod(b, NCOLS)) - (mod(s, NCOLS))) > 1
            te_count += 1
        end
    end
    qe = qe_sum / NFLOWERS
    te = te_count / NFLOWERS
    nodes_used = length(Set(nodes))
    # Purity: per node, count of flowers matching the modal species.
    pure = 0
    for k in 0:(NNODES - 1)
        counts = Dict{String, Int}()
        for f in 1:NFLOWERS
            if nodes[f] == k
                counts[species[f]] = get(counts, species[f], 0) + 1
            end
        end
        if !isempty(counts)
            pure += maximum(values(counts))
        end
    end
    purity = pure / NFLOWERS
    return qe, te, nodes_used, purity, nodes
end

function max_abs_diff(A, B)
    m = 0.0
    for k in 1:NNODES
        for j in 1:NFEAT
            d = abs(A[k, j] - B[k, j])
            if d > m
                m = d
            end
        end
    end
    return m
end

function main()
    test_grid_order()
    X, species = read_iris("iris.csv")
    Z = zscore(X)
    start_idx = read_index_file("start.csv")
    @assert length(start_idx) == NNODES
    W_simple = train_simple(Z, start_idx)
    W_fast = train_fast(Z, start_idx)
    max_diff = max_abs_diff(W_simple, W_fast)
    # Use the fast version's final weights for the reported outputs.
    W = W_fast
    qe, te, nodes_used, purity, nodes = compute_metrics(Z, W, species)

    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:(NNODES - 1)
            println(io, string(k, ",", div(k, NCOLS), ",", mod(k, NCOLS), ",",
                Printf.@sprintf("%.15g", W[k + 1, 1]), ",",
                Printf.@sprintf("%.15g", W[k + 1, 2]), ",",
                Printf.@sprintf("%.15g", W[k + 1, 3]), ",",
                Printf.@sprintf("%.15g", W[k + 1, 4])))
        end
    end
    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for f in 0:(NFLOWERS - 1)
            println(io, string(f, ",", nodes[f + 1]))
        end
    end
    open("results.json", "w") do io
        println(io, "{\"qe\": " * Printf.@sprintf("%.15g", qe) *
            ", \"te\": " * Printf.@sprintf("%.15g", te) *
            ", \"nodes_used\": " * string(nodes_used) *
            ", \"purity\": " * Printf.@sprintf("%.15g", purity) *
            ", \"max_diff\": " * Printf.@sprintf("%.15g", max_diff) * "}")
    end
    println("qe=$qe te=$te nodes_used=$nodes_used purity=$purity max_diff=$max_diff")
end

main()
