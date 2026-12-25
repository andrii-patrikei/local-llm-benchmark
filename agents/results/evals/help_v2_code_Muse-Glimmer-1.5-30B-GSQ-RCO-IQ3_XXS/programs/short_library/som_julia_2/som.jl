# Self-organizing map (Kohonen) for Iris, double precision, stdlib only.
# Arrays are stored column-major in Julia: X[dim, flower] and W[dim, node]
# are contiguous in dim for a fixed flower/node, which is the natural layout
# here. Node <-> (row, col) is explicit via functions below, never inferred
# from linear indices.

using Printf

const NROWS = 8
const NCOLS = 5
const NNODES = NROWS * NCOLS          # 40
const NDIM = 4
const NSTEP = 10000

# ---- layout helpers -------------------------------------------------------
node_row(k::Int) = div(k, NCOLS)     # k in 0..39, row 0..7
node_col(k::Int) = rem(k, NCOLS)     # col 0..4

# Self-test of the 0-based row/col <-> node order on a small 3 x 4 pattern.
# A[r+1, c+1] (Julia 1-based) must equal the node number r*4 + c.
function test_layout_3x4()
    rows, cols = 3, 4
    A = zeros(Int, rows, cols)
    for r in 0:(rows - 1), c in 0:(cols - 1)
        A[r + 1, c + 1] = r * cols + c
    end
    for r in 0:(rows - 1), c in 0:(cols - 1)
        @assert A[r + 1, c + 1] == r * cols + c
        @assert div(A[r + 1, c + 1], cols) == r
        @assert rem(A[r + 1, c + 1], cols) == c
    end
    # The same convention applied to the real map:
    for k in 0:(NNODES - 1)
        @assert node_row(k) * NCOLS + node_col(k) == k
        @assert 0 <= node_row(k) < NROWS && 0 <= node_col(k) < NCOLS
    end
    return true
end

# ---- parsing --------------------------------------------------------------
function parse_iris(path::String)
    lines = readlines(path)
    n = length(lines) - 1
    X = zeros(Float64, NDIM, n)
    species = Vector{String}(undef, n)
    for i in 1:n
        parts = split(lines[i + 1], ',')
        for d in 1:NDIM
            X[d, i] = parse(Float64, parts[d])
        end
        species[i] = strip(parts[5], ['"', ' '])
    end
    return X, species
end

function parse_indices(path::String)
    lines = readlines(path)
    return [parse(Int, strip(l)) for l in lines[2:end]]
end

# ---- z-score (population sd, divide by n) ---------------------------------
function zscore(X::Matrix{Float64})
    n = size(X, 2)
    Z = similar(X)
    for d in 1:NDIM
        mu = 0.0
        for i in 1:n
            mu += X[d, i]
        end
        mu /= n
        var = 0.0
        for i in 1:n
            var += (X[d, i] - mu)^2
        end
        var /= n
        sd = sqrt(var)
        for i in 1:n
            Z[d, i] = (X[d, i] - mu) / sd
        end
    end
    return Z
end

function initial_weights(Z::Matrix{Float64}, start::Vector{Int})
    W = zeros(Float64, NDIM, NNODES)
    for k in 0:(NNODES - 1)
        flower = start[k + 1]          # start[k] in the task, 0-based
        for d in 1:NDIM
            W[d, k + 1] = Z[d, flower + 1]
        end
    end
    return W
end

function schedule(t::Int)
    frac = t / (NSTEP - 1)            # t / 9999
    alpha = 0.5 * (0.01 / 0.5)^frac
    sigma = 3.0 * (0.5 / 3.0)^frac
    return alpha, sigma
end

# Squared Euclidean distance between a data vector (length NDIM) and one
# weight column. Used by both versions; the versions differ in the update.
function dist2_col(x::Vector{Float64}, W::Matrix{Float64}, k::Int)
    s = 0.0
    for d in 1:NDIM
        diff = x[d] - W[d, k]
        s += diff * diff
    end
    return s
end

# ---- simple version: plain scalar loops -----------------------------------
function train_simple(Z::Matrix{Float64}, start::Vector{Int}, order::Vector{Int})
    W = initial_weights(Z, start)
    for t in 0:(NSTEP - 1)
        x = Vector{Float64}(undef, NDIM)
        for d in 1:NDIM
            x[d] = Z[d, order[t + 1] + 1]
        end
        # Best node: smallest squared distance, ties -> lower node number.
        best = 0
        bestd = dist2_col(x, W, 1)
        for k in 2:NNODES
            d2 = dist2_col(x, W, k)
            if d2 < bestd
                bestd = d2
                best = k - 1
            end
        end
        alpha, sigma = schedule(t)
        br, bc = node_row(best), node_col(best)
        for k in 0:(NNODES - 1)
            d2 = (node_row(k) - br)^2 + (node_col(k) - bc)^2
            h = alpha * exp(-d2 / (2 * sigma^2))
            for d in 1:NDIM
                W[d, k + 1] = W[d, k + 1] + h * (x[d] - W[d, k + 1])
            end
        end
    end
    return W
end

# ---- fast version: vectorised over dimensions / nodes ----------------------
function train_fast(Z::Matrix{Float64}, start::Vector{Int}, order::Vector{Int})
    W = initial_weights(Z, start)
    rows = [node_row(k) for k in 0:(NNODES - 1)]
    cols = [node_col(k) for k in 0:(NNODES - 1)]
    for t in 0:(NSTEP - 1)
        x = Z[:, order[t + 1] + 1]           # column-major slice, contiguous
        # Distances to all nodes at once: each column of W is one node.
        d2s = vec(sum((W .- x).^2, dims = 1))   # length NNODES
        best = argmin(d2s) - 1                  # argmin returns first (lowest)
        alpha, sigma = schedule(t)
        grid_d2 = (rows .- rows[best + 1]).^2 .+ (cols .- cols[best + 1]).^2
        factors = alpha .* exp.(-grid_d2 ./ (2 * sigma^2))   # per node
        # Broadcast per-node factor over the 4 rows of W.
        W .= W .+ (x .- W) .* factors'        # factors' is 1 x NNODES
    end
    return W
end

# ---- evaluation ------------------------------------------------------------
# Returns (best nodes 0-based per flower, qe, te, nodes_used, purity)
function evaluate(W::Matrix{Float64}, Z::Matrix{Float64}, species::Vector{String})
    n = size(Z, 2)
    bests = Vector{Int}(undef, n)
    qe_sum = 0.0
    te_count = 0
    used = Set{Int}()
    for i in 1:n
        x = Z[:, i]
        d2s = vec(sum((W .- x).^2, dims = 1))
        b = argmin(d2s) - 1
        bests[i] = b
        qe_sum += sqrt(d2s[b + 1])
        # Second best: smallest distance among nodes != b (lowest on ties).
        second = -1
        second_d = Inf
        for k in 0:(NNODES - 1)
            if k != b && d2s[k + 1] < second_d
                second_d = d2s[k + 1]
                second = k
            end
        end
        if abs(node_row(b) - node_row(second)) > 1 ||
           abs(node_col(b) - node_col(second)) > 1
            te_count += 1
        end
        push!(used, b)
    end
    qe = qe_sum / n
    te = te_count / n
    nodes_used = length(used)
    # Purity: per node, count of the single most frequent species
    # (on a tie only one species counts, i.e. just the max count).
    pure = 0
    for k in 0:(NNODES - 1)
        counts = Dict{String, Int}()
        for i in 1:n
            if bests[i] == k
                counts[species[i]] = get(counts, species[i], 0) + 1
            end
        end
        if !isempty(counts)
            pure += maximum(values(counts))
        end
    end
    purity = pure / n
    return bests, qe, te, nodes_used, purity
end

function main()
    test_layout_3x4()
    X, species = parse_iris("iris.csv")
    Z = zscore(X)
    start = parse_indices("start.csv")
    order = parse_indices("order.csv")
    @assert length(start) == NNODES && length(order) == NSTEP

    W_simple = train_simple(Z, start, order)
    W_fast = train_fast(Z, start, order)

    max_diff = maximum(abs.(W_simple .- W_fast))
    # Use the fast version's final weights for the reported outputs
    # (the two agree to within max_diff).
    W = W_fast
    bests, qe, te, nodes_used, purity = evaluate(W, Z, species)

    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:(NNODES - 1)
            write(io, @sprintf("%d,%d,%d,%.17g,%.17g,%.17g,%.17g\n",
                               k, node_row(k), node_col(k),
                               W[1, k + 1], W[2, k + 1], W[3, k + 1], W[4, k + 1]))
        end
    end
    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for i in 0:(length(bests) - 1)
            println(io, "$i,$(bests[i + 1])")
        end
    end
    open("results.json", "w") do io
        write(io, @sprintf(
            "{\"qe\": %.17g, \"te\": %.17g, \"nodes_used\": %d, \"purity\": %.17g, \"max_diff\": %.17g}",
            qe, te, nodes_used, purity, max_diff))
        println(io)
    end
    println("qe=$qe te=$te nodes_used=$nodes_used purity=$purity max_diff=$max_diff")
end

main()
