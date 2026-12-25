using Printf

const NROWS = 8
const NCOLS = 5
const NNODES = 40
const NDIM = 4
const NDATA = 150
const NSTEPS = 10000

# Node k (0-based): row = div(k, 5), col = mod(k, 5).
# Julia arrays are column-major: element (r, c) is stored before (r+1, c)
# in linear order, and column c+1 corresponds to node index.
# The test below verifies this on a 3 x 4 pattern before training.

function test_layout()
    # 3 rows x 4 columns, filled in Julia's column-major order 1..12.
    A = zeros(Int, 3, 4)
    for idx in 1:12
        A[idx] = idx  # linear (column-major) indexing
    end
    # Column 1 holds rows 1,2,3 -> values 1,2,3; column 2 holds 4,5,6, etc.
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    # Node mapping: node 0 -> (0,0), node 4 -> (0,4), node 5 -> (1,0),
    # node 39 -> (7,4). In 1-based array coordinates these are (1,1),
    # (1,5), (2,1), (8,5).
    @assert (div(0, 5), mod(0, 5)) == (0, 0)
    @assert (div(4, 5), mod(4, 5)) == (0, 4)
    @assert (div(5, 5), mod(5, 5)) == (1, 0)
    @assert (div(39, 5), mod(39, 5)) == (7, 4)
    @assert A[1, 1] == 1  # node 0 sits in the first stored column
    return true
end

function parse_iris(path)
    lines = readlines(path)
    X = zeros(Float64, NDIM, NDATA)
    species = Vector{String}(undef, NDATA)
    for i in 1:NDATA
        parts = split(lines[i + 1], ',')
        # parts[1..4] are numbers; parts[5] is a quoted species name.
        for d in 1:NDIM
            X[d, i] = parse(Float64, parts[d])
        end
        s = parts[5]
        species[i] = strip(s, ['"', '\r'])
    end
    return X, species
end

function parse_int_file(path)
    lines = readlines(path)
    vals = Vector{Int}(undef, length(lines) - 1)
    for i in 1:(length(lines) - 1)
        vals[i] = parse(Int, strip(lines[i + 1]))
    end
    return vals
end

function zscore(X)
    Z = zeros(Float64, NDIM, NDATA)
    for d in 1:NDIM
        mean_d = 0.0
        for i in 1:NDATA
            mean_d += X[d, i]
        end
        mean_d /= NDATA
        var_d = 0.0
        for i in 1:NDATA
            diff = X[d, i] - mean_d
            var_d += diff * diff
        end
        var_d /= NDATA  # divide by n, not n-1
        sd_d = sqrt(var_d)
        for i in 1:NDATA
            Z[d, i] = (X[d, i] - mean_d) / sd_d
        end
    end
    return Z
end

function init_weights(Z, start)
    W = zeros(Float64, NDIM, NNODES)
    for k in 0:(NNODES - 1)
        flower = start[k + 1]  # 0-based flower number
        for d in 1:NDIM
            W[d, k + 1] = Z[d, flower + 1]
        end
    end
    return W
end

function best_node_simple(W, x)
    best = 0
    best_d2 = Inf
    for k in 0:(NNODES - 1)
        d2 = 0.0
        for d in 1:NDIM
            diff = x[d] - W[d, k + 1]
            d2 += diff * diff
        end
        if d2 < best_d2  # strict: ties keep the lower node number
            best_d2 = d2
            best = k
        end
    end
    return best, best_d2
end

function train_simple(W0, Z, order)
    W = copy(W0)
    for t in 0:(NSTEPS - 1)
        x = view(Z, :, order[t + 1] + 1)
        b, _ = best_node_simple(W, x)
        frac = t / (NSTEPS - 1)
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        brow = div(b, NCOLS)
        bcol = mod(b, NCOLS)
        for k in 0:(NNODES - 1)
            dr = (div(k, NCOLS)) - brow
            dc = (mod(k, NCOLS)) - bcol
            d2 = dr * dr + dc * dc
            h = exp(-d2 / (2.0 * sigma * sigma))
            for d in 1:NDIM
                W[d, k + 1] += alpha * h * (x[d] - W[d, k + 1])
            end
        end
    end
    return W
end

function train_fast(W0, Z, order)
    # Precompute all pairwise squared grid distances d2[b, k] (0-based nodes,
    # stored 1-based) once; then use vectorised updates.
    d2mat = zeros(Float64, NNODES, NNODES)
    for b in 0:(NNODES - 1)
        for k in 0:(NNODES - 1)
            dr = (div(k, NCOLS)) - (div(b, NCOLS))
            dc = (mod(k, NCOLS)) - (mod(b, NCOLS))
            d2mat[b + 1, k + 1] = dr * dr + dc * dc
        end
    end
    W = copy(W0)
    for t in 0:(NSTEPS - 1)
        x = view(Z, :, order[t + 1] + 1)
        # Same best-node rule (strict <, lowest node on ties).
        b = 0
        best_d2 = Inf
        for k in 0:(NNODES - 1)
            d2 = 0.0
            for d in 1:NDIM
                diff = x[d] - W[d, k + 1]
                d2 += diff * diff
            end
            if d2 < best_d2
                best_d2 = d2
                b = k
            end
        end
        frac = t / (NSTEPS - 1)
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        # Neighbourhood factors for all nodes, one row of d2mat.
        H = exp.(-(d2mat[b + 1, :] ./ (2.0 * sigma * sigma)))
        # (alpha .* H) .* (x - W), applied column by column, elementwise
        # identical arithmetic to the simple version.
        diff = x .- W
        W .+= (alpha .* reshape(H, 1, NNODES)) .* diff
    end
    return W
end

function best_and_second(W, x)
    best = 0
    best_d2 = Inf
    second = -1
    second_d2 = Inf
    for k in 0:(NNODES - 1)
        d2 = 0.0
        for d in 1:NDIM
            diff = x[d] - W[d, k + 1]
            d2 += diff * diff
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
    return best, best_d2, second
end

function compute_metrics(W, Z, species)
    best_nodes = Vector{Int}(undef, NDATA)
    qe_sum = 0.0
    te_count = 0
    for i in 1:NDATA
        b, d2, second = best_and_second(W, view(Z, :, i))
        best_nodes[i] = b
        qe_sum += sqrt(d2)
        dr = abs((div(b, NCOLS)) - (div(second, NCOLS)))
        dc = abs((mod(b, NCOLS)) - (mod(second, NCOLS)))
        if !(dr <= 1 && dc <= 1)
            te_count += 1
        end
    end
    qe = qe_sum / NDATA
    te = te_count / NDATA
    nodes_used = length(Set(best_nodes))
    # Purity: per node, count of the most frequent species (one species
    # even on a tie, i.e. the maximum count).
    correct = 0
    for k in 0:(NNODES - 1)
        counts = Dict{String, Int}()
        for i in 1:NDATA
            if best_nodes[i] == k
                counts[species[i]] = get(counts, species[i], 0) + 1
            end
        end
        if !isempty(counts)
            correct += maximum(values(counts))
        end
    end
    purity = correct / NDATA
    return qe, te, nodes_used, purity, best_nodes
end

function main()
    test_layout()
    X, species = parse_iris("iris.csv")
    start = parse_int_file("start.csv")
    order = parse_int_file("order.csv")
    @assert length(start) == NNODES
    @assert length(order) == NSTEPS
    Z = zscore(X)
    W0 = init_weights(Z, start)
    W_simple = train_simple(W0, Z, order)
    W_fast = train_fast(W0, Z, order)
    max_diff = 0.0
    for k in 1:NNODES
        for d in 1:NDIM
            max_diff = max(max_diff, abs(W_simple[d, k] - W_fast[d, k]))
        end
    end
    # Use the fast (final) weights for the reported metrics.
    qe, te, nodes_used, purity, best_nodes = compute_metrics(W_fast, Z, species)

    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:(NNODES - 1)
            println(io, @sprintf("%d,%d,%d,%.17g,%.17g,%.17g,%.17g",
                k, div(k, NCOLS), mod(k, NCOLS),
                W_fast[1, k + 1], W_fast[2, k + 1],
                W_fast[3, k + 1], W_fast[4, k + 1]))
        end
    end
    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for i in 1:NDATA
            println(io, @sprintf("%d,%d", i - 1, best_nodes[i]))
        end
    end
    open("results.json", "w") do io
        println(io, @sprintf(
            "{\"qe\": %.17g, \"te\": %.17g, \"nodes_used\": %d, \"purity\": %.17g, \"max_diff\": %.17g}",
            qe, te, nodes_used, purity, max_diff))
    end
    println("qe=$qe te=$te nodes_used=$nodes_used purity=$purity max_diff=$max_diff")
end

main()
