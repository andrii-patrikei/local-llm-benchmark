using Printf

const NROWS = 8
const NCOLS = 5
const NNODES = 40
const NDIM = 4
const NFLOWERS = 150
const NSTEPS = 10000

# ---------- parsing ----------
function parse_iris(path)
    lines = readlines(path)
    X = zeros(Float64, NFLOWERS, NDIM)
    species = Vector{String}(undef, NFLOWERS)
    for i in 1:NFLOWERS
        parts = split(lines[i + 1], ',')
        for j in 1:NDIM
            X[i, j] = parse(Float64, parts[j])
        end
        species[i] = replace(parts[5], '"' => "")
    end
    return X, species
end

function parse_indices(path)
    lines = readlines(path)
    vals = Vector{Int}(undef, length(lines) - 1)
    for i in 1:(length(lines) - 1)
        vals[i] = parse(Int, strip(lines[i + 1]))
    end
    return vals
end

# ---------- z-score (population std, divide by n) ----------
function zscore(X)
    n = size(X, 1)
    Z = similar(X)
    for j in 1:NDIM
        mean = 0.0
        for i in 1:n
            mean += X[i, j]
        end
        mean /= n
        var = 0.0
        for i in 1:n
            var += (X[i, j] - mean)^2
        end
        var /= n
        sd = sqrt(var)
        for i in 1:n
            Z[i, j] = (X[i, j] - mean) / sd
        end
    end
    return Z
end

# node k (0-based): row = div(k, NCOLS), col = mod(k, NCOLS)
function node_row(k) return div(k, NCOLS) end
function node_col(k) return mod(k, NCOLS) end

# Orientation test on a small 3 x 4 pattern.
# Pattern value at (row, col) is row*10 + col; node index k (0-based)
# must map to row div(k,4), col mod(k,4), and the matrix row k+1
# (Julia 1-based) must hold exactly that pattern value.
function test_grid_orientation()
    nrows, ncols = 3, 4
    vals = zeros(Float64, nrows * ncols)
    for k in 0:(nrows * ncols - 1)
        r = div(k, ncols)
        c = mod(k, ncols)
        vals[k + 1] = Float64(r * 10 + c)
    end
    # check the mapping explicitly, including the corners
    @assert vals[1] == 0.0   # k=0 -> (0,0)
    @assert vals[5] == 10.0  # k=4 -> (1,0)
    @assert vals[12] == 23.0 # k=11 -> (2,3)
    for k in 0:(nrows * ncols - 1)
        @assert vals[k + 1] == Float64(div(k, ncols) * 10 + mod(k, ncols))
    end
    # same convention must hold for the real 8 x 5 map
    @assert node_row(0) == 0 && node_col(0) == 0
    @assert node_row(39) == 7 && node_col(39) == 4
    @assert node_row(5) == 1 && node_col(5) == 0
    @assert node_row(6) == 1 && node_col(6) == 1
    return true
end

function initial_weights(Z, start)
    W = zeros(Float64, NNODES, NDIM)
    for k in 1:NNODES
        flower = start[k] + 1  # convert 0-based to Julia index
        for j in 1:NDIM
            W[k, j] = Z[flower, j]
        end
    end
    return W
end

# ---------- simple version: plain loops ----------
function best_node_simple(Zrow, W)
    best = 1
    bestd = Inf
    for k in 1:NNODES
        d = 0.0
        for j in 1:NDIM
            diff = Zrow[j] - W[k, j]
            d += diff * diff
        end
        if d < bestd  # strict: lower node wins ties
            bestd = d
            best = k
        end
    end
    return best, bestd
end

function train_simple(Z, W0, order)
    W = copy(W0)
    for t in 0:(NSTEPS - 1)
        frac = t / (NSTEPS - 1)
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        xidx = order[t + 1] + 1
        b, _ = best_node_simple(view(Z, xidx, :), W)
        brow = node_row(b - 1)
        bcol = node_col(b - 1)
        for k in 1:NNODES
            dr = node_row(k - 1) - brow
            dc = node_col(k - 1) - bcol
            d2 = dr * dr + dc * dc
            factor = alpha * exp(-d2 / (2 * sigma^2))
            for j in 1:NDIM
                W[k, j] += factor * (Z[xidx, j] - W[k, j])
            end
        end
    end
    return W
end

# ---------- fast version: precomputed grid distances, vectorised updates ----------
function train_fast(Z, W0, order)
    W = copy(W0)
    # griddist[k, b] = squared grid distance between nodes k and b (1-based)
    griddist = zeros(Float64, NNODES, NNODES)
    for k in 1:NNODES
        for b in 1:NNODES
            dr = node_row(k - 1) - node_row(b - 1)
            dc = node_col(k - 1) - node_col(b - 1)
            griddist[k, b] = Float64(dr * dr + dc * dc)
        end
    end
    for t in 0:(NSTEPS - 1)
        frac = t / (NSTEPS - 1)
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        xidx = order[t + 1] + 1
        # vectorised squared distances, argmin returns first (lowest) on ties
        d2vec = vec(sum((W .- Z[xidx, :]') .^ 2, dims = 2))
        b = argmin(d2vec)
        factor = alpha .* exp.(-griddist[:, b] ./ (2 * sigma^2))
        for j in 1:NDIM
            W[:, j] .+= factor .* (Z[xidx, j] .- W[:, j])
        end
    end
    return W
end

# ---------- evaluation ----------
function evaluate(Z, W, species)
    best_nodes = Vector{Int}(undef, NFLOWERS)
    qe_sum = 0.0
    te_count = 0
    for i in 1:NFLOWERS
        dists = Vector{Float64}(undef, NNODES)
        for k in 1:NNODES
            d = 0.0
            for j in 1:NDIM
                diff = Z[i, j] - W[k, j]
                d += diff * diff
            end
            dists[k] = d
        end
        # order nodes by (distance, node number)
        perm = sortperm(collect(zip(dists, 1:NNODES)))
        b = perm[1]
        s = perm[2]
        best_nodes[i] = b - 1  # back to 0-based
        qe_sum += sqrt(dists[b])
        if abs(node_row(b - 1) - node_row(s - 1)) > 1 || abs(node_col(b - 1) - node_col(s - 1)) > 1
            te_count += 1
        end
    end
    qe = qe_sum / NFLOWERS
    te = te_count / NFLOWERS
    nodes_used = length(Set(best_nodes))
    # purity: per node, count of the most frequent species only (ties: one only)
    purity_sum = 0
    for k in 0:(NNODES - 1)
        counts = Dict{String, Int}()
        for i in 1:NFLOWERS
            if best_nodes[i] == k
                counts[species[i]] = get(counts, species[i], 0) + 1
            end
        end
        if !isempty(counts)
            purity_sum += maximum(values(counts))
        end
    end
    purity = purity_sum / NFLOWERS
    return qe, te, nodes_used, purity, best_nodes
end

function fmt17(x) return Printf.@sprintf("%.17g", x) end

function main()
    test_grid_orientation()
    X, species = parse_iris("iris.csv")
    start = parse_indices("start.csv")
    order = parse_indices("order.csv")
    @assert length(start) == NNODES
    @assert length(order) == NSTEPS
    Z = zscore(X)
    W0 = initial_weights(Z, start)
    W_simple = train_simple(Z, W0, order)
    W_fast = train_fast(Z, W0, order)
    max_diff = 0.0
    for k in 1:NNODES
        for j in 1:NDIM
            max_diff = max(max_diff, abs(W_simple[k, j] - W_fast[k, j]))
        end
    end
    qe, te, nodes_used, purity, best_nodes = evaluate(Z, W_simple, species)

    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:(NNODES - 1)
            println(io, join([k, node_row(k), node_col(k),
                              fmt17(W_simple[k + 1, 1]), fmt17(W_simple[k + 1, 2]),
                              fmt17(W_simple[k + 1, 3]), fmt17(W_simple[k + 1, 4])], ","))
        end
    end
    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for i in 0:(NFLOWERS - 1)
            println(io, string(i, ",", best_nodes[i + 1]))
        end
    end
    open("results.json", "w") do io
        println(io, "{\"qe\": $(fmt17(qe)), \"te\": $(fmt17(te)), \"nodes_used\": $nodes_used, \"purity\": $(fmt17(purity)), \"max_diff\": $(fmt17(max_diff))}")
    end
    println("qe=$qe te=$te nodes_used=$nodes_used purity=$purity max_diff=$max_diff")
end

main()
