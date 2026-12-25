using Printf

const NROWS = 8
const NCOLS = 5
const NNODES = NROWS * NCOLS  # 40
const NDIM = 4
const NFLOWERS = 150
const NSTEPS = 10000

# ---------------------------------------------------------------------------
# Small orientation test (3 x 4 pattern) run before training.
# Julia arrays are column-major and indexed [row, column] (1-based here).
# A 3-row x 4-column matrix M with M[r, c] = 10*r + c must satisfy
# M[2, 3] == 23 and the linear (column-major) order 11, 21, 31, 12, ...
# ---------------------------------------------------------------------------
function test_grid_orientation()
    M = zeros(Int, 3, 4)
    for r in 1:3
        for c in 1:4
            M[r, c] = 10 * r + c
        end
    end
    @assert size(M) == (3, 4)
    @assert M[2, 3] == 23
    @assert M[1, 4] == 14
    @assert vec(M) == [11, 21, 31, 12, 22, 32, 13, 23, 33, 14, 24, 34]
    # Node numbering: node k (0-based) -> row = div(k, 5), col = rem(k, 5)
    @assert node_row(0) == 0 && node_col(0) == 0
    @assert node_row(6) == 1 && node_col(6) == 1
    @assert node_row(39) == 7 && node_col(39) == 4
    @assert node_row(5) == 1 && node_col(5) == 0
    println("orientation test passed (3x4 pattern, column-major)")
end

node_row(k::Int) = div(k, NCOLS)
node_col(k::Int) = rem(k, NCOLS)

# ---------------------------------------------------------------------------
# Input parsing (only standard library).
# ---------------------------------------------------------------------------
function strip_quotes(s::AbstractString)
    t = strip(s)
    if startswith(t, "\"") && endswith(t, "\"") && length(t) >= 2
        return t[2:end-1]
    end
    return String(t)
end

function read_iris(path::AbstractString)
    lines = readlines(path)
    X = zeros(Float64, NDIM, NFLOWERS)
    species = Vector{String}(undef, NFLOWERS)
    for i in 1:NFLOWERS
        parts = split(lines[i + 1], ',')
        for d in 1:NDIM
            X[d, i] = parse(Float64, strip_quotes(parts[d]))
        end
        species[i] = strip_quotes(parts[5])
    end
    return X, species
end

function read_indices(path::AbstractString)
    lines = readlines(path)
    vals = Int[]
    for line in lines[2:end]
        if !isempty(strip(line))
            push!(vals, parse(Int, strip(line)))
        end
    end
    return vals
end

function zscore(X::Matrix{Float64})
    Z = similar(X)
    n = size(X, 2)
    for d in 1:NDIM
        mean = 0.0
        for i in 1:n
            mean += X[d, i]
        end
        mean /= n
        var = 0.0
        for i in 1:n
            var += (X[d, i] - mean)^2
        end
        var /= n
        sd = sqrt(var)
        for i in 1:n
            Z[d, i] = (X[d, i] - mean) / sd
        end
    end
    return Z
end

function initial_weights(Z::Matrix{Float64}, start::Vector{Int})
    W = zeros(Float64, NDIM, NNODES)
    for k in 1:NNODES
        flower = start[k]  # 0-based flower number
        for d in 1:NDIM
            W[d, k] = Z[d, flower + 1]
        end
    end
    return W
end

# ---------------------------------------------------------------------------
# Simple version: plain loops everywhere.
# ---------------------------------------------------------------------------
function best_node_simple(Z::Matrix{Float64}, W::Matrix{Float64}, flower::Int)
    best = 1
    best_d2 = Inf
    for k in 1:NNODES
        d2 = 0.0
        for d in 1:NDIM
            diff = Z[d, flower + 1] - W[d, k]
            d2 += diff * diff
        end
        if d2 < best_d2
            best_d2 = d2
            best = k
        end
    end
    return best
end

function train_simple(Z::Matrix{Float64}, W::Matrix{Float64}, order::Vector{Int})
    for t in 0:(NSTEPS - 1)
        flower = order[t + 1]  # 0-based flower number
        b = best_node_simple(Z, W, flower)
        br = node_row(b - 1)
        bc = node_col(b - 1)
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3 * (0.5 / 3)^(t / 9999)
        for k in 1:NNODES
            dr = node_row(k - 1) - br
            dc = node_col(k - 1) - bc
            d2 = dr * dr + dc * dc
            h = alpha * exp(-d2 / (2 * sigma * sigma))
            for d in 1:NDIM
                W[d, k] = W[d, k] + h * (Z[d, flower + 1] - W[d, k])
            end
        end
    end
    return W
end

# ---------------------------------------------------------------------------
# Fast version: vectorised distance / neighbourhood / update.
# W[d, k] layout is kept identical; broadcasting operates elementwise.
# ---------------------------------------------------------------------------
function best_node_fast(Z::Matrix{Float64}, W::Matrix{Float64}, flower::Int)
    diff = Z[:, flower + 1] .- W          # 4 x 40
    d2 = sum(diff .^ 2, dims = 1)         # 1 x 40, sums over dims 1..4
    return argmin(vec(d2))                # first (lowest) index on ties
end

function train_fast(Z::Matrix{Float64}, W::Matrix{Float64}, order::Vector{Int})
    rows = [node_row(k - 1) for k in 1:NNODES]
    cols = [node_col(k - 1) for k in 1:NNODES]
    for t in 0:(NSTEPS - 1)
        flower = order[t + 1]
        b = best_node_fast(Z, W, flower)
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3 * (0.5 / 3)^(t / 9999)
        d2 = (rows .- rows[b]) .^ 2 .+ (cols .- cols[b]) .^ 2
        h = alpha .* exp.(-d2 ./ (2 * sigma * sigma))
        x = Z[:, flower + 1]
        W .= W .+ h' .* (x .- W)   # h' is 1 x 40, broadcast over dims
    end
    return W
end

# ---------------------------------------------------------------------------
# Metrics with the final weights.
# ---------------------------------------------------------------------------
function distances_to_all(Z::Matrix{Float64}, W::Matrix{Float64}, flower::Int)
    dists = Vector{Float64}(undef, NNODES)
    for k in 1:NNODES
        s = 0.0
        for d in 1:NDIM
            diff = Z[d, flower + 1] - W[d, k]
            s += diff * diff
        end
        dists[k] = sqrt(s)
    end
    return dists
end

function main()
    test_grid_orientation()
    X, species = read_iris("iris.csv")
    start = read_indices("start.csv")
    order = read_indices("order.csv")
    @assert length(start) == NNODES
    @assert length(order) == NSTEPS

    Z = zscore(X)
    W0 = initial_weights(Z, start)

    W_simple = train_simple(Z, deepcopy(W0), order)
    W_fast = train_fast(Z, deepcopy(W0), order)

    max_diff = 0.0
    for d in 1:NDIM, k in 1:NNODES
        max_diff = max(max_diff, abs(W_simple[d, k] - W_fast[d, k]))
    end
    println("max_diff between simple and fast: ", max_diff)

    # Use the fast final weights (identical up to max_diff) for metrics.
    W = W_fast
    best_nodes = Vector{Int}(undef, NFLOWERS)
    qe_sum = 0.0
    te_count = 0
    # species counts per node: counts[node, species_index]
    uniq_species = unique(species)
    counts = zeros(Int, NNODES, length(uniq_species))
    sp_index = Dict{String, Int}(s => i for (i, s) in enumerate(uniq_species))

    for i in 1:NFLOWERS
        dists = distances_to_all(Z, W, i - 1)
        # best and second best (lowest index on ties)
        best = 1
        second = 0
        for k in 2:NNODES
            if dists[k] < dists[best]
                second = best
                best = k
            elseif second == 0 || dists[k] < dists[second]
                second = k
            end
        end
        best_nodes[i] = best
        qe_sum += dists[best]
        if abs(node_row(best - 1) - node_row(second - 1)) > 1 ||
           abs(node_col(best - 1) - node_col(second - 1)) > 1
            te_count += 1
        end
        counts[best, sp_index[species[i]]] += 1
    end

    qe = qe_sum / NFLOWERS
    te = te_count / NFLOWERS
    # Unambiguous count of used nodes:
    nodes_used = 0
    purity_num = 0
    for k in 1:NNODES
        if any(counts[k, :] .> 0)
            nodes_used += 1
        end
        purity_num += maximum(counts[k, :])
    end
    purity = purity_num / NFLOWERS
    println("qe=", qe, " te=", te, " nodes_used=", nodes_used, " purity=", purity)

    # weights.csv: node,row,col,w1,w2,w3,w4
    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 1:NNODES
            print(io, k - 1, ",", node_row(k - 1), ",", node_col(k - 1))
            for d in 1:NDIM
                print(io, ",", @sprintf("%.17g", W[d, k]))
            end
            println(io)
        end
    end

    # nodes.csv: flower,node
    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for i in 1:NFLOWERS
            println(io, (i - 1), ",", (best_nodes[i] - 1))
        end
    end

    # results.json
    open("results.json", "w") do io
        println(io, "{")
        println(io, "  \"qe\": ", @sprintf("%.17g", qe), ",")
        println(io, "  \"te\": ", @sprintf("%.17g", te), ",")
        println(io, "  \"nodes_used\": ", nodes_used, ",")
        println(io, "  \"purity\": ", @sprintf("%.17g", purity), ",")
        println(io, "  \"max_diff\": ", @sprintf("%.17g", max_diff))
        println(io, "}")
    end
end

main()
