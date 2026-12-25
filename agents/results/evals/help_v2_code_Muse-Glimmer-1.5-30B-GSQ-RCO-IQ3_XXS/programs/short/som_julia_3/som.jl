using Printf

# ---------- small 3 x 4 pattern test for Julia column-major order ----------
function test_grid_order()
    # Build a 3-row x 4-column array by explicit loops, row by row.
    # Julia stores column-by-column, so A[r,c] must be addressed by (r,c),
    # not by a flattened row-major position.
    A = zeros(Float64, 3, 4)
    for r in 1:3
        for c in 1:4
            A[r, c] = Float64((r - 1) * 4 + (c - 1))  # row-major value
        end
    end
    # Spot checks: row 1 is 0,1,2,3; row 2 is 4,5,6,7; row 3 is 8,9,10,11
    @assert(A[1, 1] == 0 && A[1, 4] == 3)
    @assert(A[2, 1] == 4 && A[2, 3] == 6)
    @assert(A[3, 4] == 11)
    @assert(size(A) == (3, 4))
    # Node mapping used everywhere: node k -> row = div(k,5), col = mod(k,5)
    for k in 0:39
        @assert(k == (div(k,5)) * 5 + (mod(k,5)))
        @assert(0 <= div(k,5) <= 7 && 0 <= mod(k,5) <= 4)
    end
    @assert((div(0,5), mod(0,5)) == (0, 0))
    @assert((div(39,5), mod(39,5)) == (7, 4))
    @assert((div(5,5), mod(5,5)) == (1, 0))
    return true
end

# ---------- parsing helpers ----------
function parse_iris(path)
    lines = readlines(path)
    X = zeros(Float64, 150, 4)
    species = Vector{String}(undef, 150)
    for i in 1:150
        parts = split(lines[i + 1], ',')
        for d in 1:4
            X[i, d] = parse(Float64, strip(parts[d]))
        end
        s = strip(parts[5])
        species[i] = strip(replace(s, "\"" => ""))
    end
    return X, species
end

function parse_ints(path)
    lines = readlines(path)
    vals = Int[]
    for line in lines[2:end]
        push!(vals, parse(Int, strip(line)))
    end
    return vals
end

function zscore(X)
    n = size(X, 1)
    Z = similar(X)
    for d in 1:4
        mean = 0.0
        for i in 1:n
            mean += X[i, d]
        end
        mean /= n
        var = 0.0
        for i in 1:n
            var += (X[i, d] - mean)^2
        end
        var /= n  # divide by n, not n-1
        sd = sqrt(var)
        for i in 1:n
            Z[i, d] = (X[i, d] - mean) / sd
        end
    end
    return Z
end

# ---------- simple version: weights as vector of vectors, plain loops ----------
function best_match_simple(x, W)
    best = 1
    bestd = Inf
    for k in 1:length(W)
        d2 = 0.0
        for d in 1:4
            diff = x[d] - W[k][d]
            d2 += diff * diff
        end
        if d2 < bestd  # strict: ties keep lower node number
            bestd = d2
            best = k
        end
    end
    return best  # 1-based; node number = best-1
end

function train_simple(Z, start, order)
    W = Vector{Vector{Float64}}(undef, 40)
    for k in 0:39
        W[k + 1] = copy(Z[start[k + 1] + 1, :])  # z-scored flower start[k]
    end
    rows = [div(k,5) for k in 0:39]
    cols = [mod(k,5) for k in 0:39]
    for t in 0:9999
        x = Z[order[t + 1] + 1, :]
        b = best_match_simple(x, W) - 1  # 0-based node
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3.0 * (0.5 / 3.0)^(t / 9999)
        for k in 0:39
            d2 = (rows[k + 1] - rows[b + 1])^2 + (cols[k + 1] - cols[b + 1])^2
            h = alpha * exp(-d2 / (2 * sigma^2))
            for d in 1:4
                W[k + 1][d] = W[k + 1][d] + h * (x[d] - W[k + 1][d])
            end
        end
    end
    return W
end

# ---------- fast version: weights as 40 x 4 matrix, vectorised ----------
function best_match_fast(x, W)
    # Compute squared distances in dimension order 1..4, then first minimum.
    d2 = zeros(Float64, 40)
    for k in 1:40
        s = 0.0
        for d in 1:4
            diff = x[d] - W[k, d]
            s += diff * diff
        end
        d2[k] = s
    end
    best = 1
    for k in 2:40
        if d2[k] < d2[best]
            best = k
        end
    end
    return best
end

function train_fast(Z, start, order)
    W = zeros(Float64, 40, 4)
    for k in 0:39
        for d in 1:4
            W[k + 1, d] = Z[start[k + 1] + 1, d]
        end
    end
    rows = [div(k,5) for k in 0:39]
    cols = [mod(k,5) for k in 0:39]
    for t in 0:9999
        x = Z[order[t + 1] + 1, :]
        b = best_match_fast(x, W) - 1
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3.0 * (0.5 / 3.0)^(t / 9999)
        # Neighbourhood influence for all nodes, computed vector-wise.
        h = Vector{Float64}(undef, 40)
        for k in 0:39
            d2 = (rows[k + 1] - rows[b + 1])^2 + (cols[k + 1] - cols[b + 1])^2
            h[k + 1] = alpha * exp(-d2 / (2 * sigma^2))
        end
        # Elementwise update; each element uses the same formula as simple version.
        for k in 1:40
            hk = h[k]
            for d in 1:4
                W[k, d] = W[k, d] + hk * (x[d] - W[k, d])
            end
        end
    end
    return W
end

function main()
    test_grid_order()
    X, species = parse_iris("iris.csv")
    start = parse_ints("start.csv")
    order = parse_ints("order.csv")
    @assert(length(start) == 40 && length(order) == 10000)
    Z = zscore(X)

    W_simple = train_simple(Z, start, order)
    W_fast = train_fast(Z, start, order)

    max_diff = 0.0
    for k in 1:40
        for d in 1:4
            max_diff = max(max_diff, abs(W_simple[k][d] - W_fast[k, d]))
        end
    end

    # Use the fast (final) weights for metrics / outputs.
    # Convert to a plain 40 x 4 matrix for metric computation.
    Wm = zeros(Float64, 40, 4)
    for k in 1:40, d in 1:4
        Wm[k, d] = W_fast[k, d]
    end

    best_nodes = Int[]
    qe_sum = 0.0
    te_count = 0
    dists_all = Vector{Vector{Float64}}(undef, 150)
    for i in 1:150
        x = Z[i, :]
        d2 = zeros(Float64, 40)
        for k in 1:40
            s = 0.0
            for d in 1:4
                diff = x[d] - Wm[k, d]
                s += diff * diff
            end
            d2[k] = s
        end
        dists_all[i] = d2
        # best: smallest distance, tie -> lower node number
        b = 1
        for k in 2:40
            if d2[k] < d2[b]
                b = k
            end
        end
        push!(best_nodes, b - 1)
        qe_sum += sqrt(d2[b])
        # second best: smallest distance among nodes != b, tie -> lower number
        second = -1
        for k in 1:40
            if k == b
                continue
            end
            if second == -1 || d2[k] < d2[second]
                second = k
            end
        end
        if abs(div((b - 1),5) - div((second - 1),5)) > 1 || abs(mod((b - 1),5) - mod((second - 1),5)) > 1
            te_count += 1
        end
    end
    qe = qe_sum / 150
    te = te_count / 150
    nodes_used = length(Set(best_nodes))

    # Purity: per node, count of most frequent species (ties: only one counts,
    # i.e. the maximum count, not the sum over tied species).
    purity_num = 0
    for k in 0:39
        counts = Dict{String, Int}()
        for i in 1:150
            if best_nodes[i] == k
                counts[species[i]] = get(counts, species[i], 0) + 1
            end
        end
        if !isempty(counts)
            purity_num += maximum(values(counts))
        end
    end
    purity = purity_num / 150

    # weights.csv
    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:39
            println(io, join([string(k), string(div(k,5)), string(mod(k,5)),
                              @sprintf("%.17g", Wm[k + 1, 1]),
                              @sprintf("%.17g", Wm[k + 1, 2]),
                              @sprintf("%.17g", Wm[k + 1, 3]),
                              @sprintf("%.17g", Wm[k + 1, 4])], ","))
        end
    end

    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for i in 0:149
            println(io, string(i), ",", string(best_nodes[i + 1]))
        end
    end

    open("results.json", "w") do io
        write(io, "{\"qe\": " * @sprintf("%.17g", qe) *
                 ", \"te\": " * @sprintf("%.17g", te) *
                 ", \"nodes_used\": " * string(nodes_used) *
                 ", \"purity\": " * @sprintf("%.17g", purity) *
                 ", \"max_diff\": " * @sprintf("%.17g", max_diff) * "}")
    end
    println("qe=$qe te=$te nodes_used=$nodes_used purity=$purity max_diff=$max_diff")
end

main()
