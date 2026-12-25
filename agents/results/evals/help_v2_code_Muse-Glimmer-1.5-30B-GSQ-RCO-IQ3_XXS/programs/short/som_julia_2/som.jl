using Printf

# ---------- CSV helpers ----------
function strip_quotes(s::AbstractString)
    t = strip(s)
    if startswith(t, "\"") && endswith(t, "\"") && length(t) >= 2
        return t[2:end-1]
    end
    return t
end

function read_iris(path::AbstractString)
    lines = readlines(path)
    # header is lines[1]
    n = length(lines) - 1
    Xraw = zeros(Float64, n, 4)
    species = Vector{String}(undef, n)
    for i in 1:n
        parts = split(lines[i+1], ',')
        for d in 1:4
            Xraw[i, d] = parse(Float64, strip(parts[d]))
        end
        species[i] = strip_quotes(parts[5])
    end
    return Xraw, species
end

function read_indices(path::AbstractString)
    lines = readlines(path)
    vals = Int[]
    for line in lines[2:end]
        t = strip(line)
        isempty(t) && continue
        push!(vals, parse(Int, t))
    end
    return vals
end

function zscore(Xraw::Matrix{Float64})
    n = size(Xraw, 1)
    Z = zeros(Float64, n, 4)
    for d in 1:4
        mu = 0.0
        for i in 1:n
            mu += Xraw[i, d]
        end
        mu /= n
        var = 0.0
        for i in 1:n
            var += (Xraw[i, d] - mu)^2
        end
        var /= n
        sd = sqrt(var)
        for i in 1:n
            Z[i, d] = (Xraw[i, d] - mu) / sd
        end
    end
    return Z
end

# Small indexing test: Julia is column-major. A 3 x 4 pattern
# A[r, c] must be row r, column c regardless of storage order.
function test_indexing()
    A = zeros(Float64, 3, 4)
    for r in 1:3, c in 1:4
        A[r, c] = 10 * r + c
    end
    @assert A[1, 1] == 11
    @assert A[3, 4] == 34
    @assert A[2, 3] == 23
    # column-major linear order: first column first
    @assert vec(A)[1] == 11
    @assert vec(A)[3] == 31
    @assert vec(A)[4] == 12
    @assert vec(A)[5] == 22
    return true
end

function init_simple(Z::Matrix{Float64}, start::Vector{Int})
    # W[k, d] : node k (1-based here), dimension d
    W = zeros(Float64, 40, 4)
    for k in 1:40
        f = start[k] + 1  # 0-based flower -> 1-based
        for d in 1:4
            W[k, d] = Z[f, d]
        end
    end
    return W
end

function init_fast(Z::Matrix{Float64}, start::Vector{Int})
    # W[d, k] : dimension d, node k (column-major friendly)
    W = zeros(Float64, 4, 40)
    for k in 1:40
        f = start[k] + 1
        for d in 1:4
            W[d, k] = Z[f, d]
        end
    end
    return W
end

# ---------- Simple version: plain loops ----------
function train_simple(Z::Matrix{Float64}, order::Vector{Int}, W::Matrix{Float64})
    for t in 0:9999
        idx = order[t+1] + 1  # 1-based flower
        # best node
        best = 1
        best_dist = Inf
        for k in 1:40
            d2 = 0.0
            for d in 1:4
                diff = Z[idx, d] - W[k, d]
                d2 += diff * diff
            end
            if d2 < best_dist
                best_dist = d2
                best = k
            end
        end
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3 * (0.5 / 3)^(t / 9999)
        brow = div(best - 1, 5)
        bcol = mod(best - 1, 5)
        for k in 1:40
            krow = div(k - 1, 5)
            kcol = mod(k - 1, 5)
            d2grid = (krow - brow)^2 + (kcol - bcol)^2
            factor = alpha * exp(-d2grid / (2 * sigma^2))
            for d in 1:4
                W[k, d] += factor * (Z[idx, d] - W[k, d])
            end
        end
    end
    return W
end

# ---------- Fast version ----------
function train_fast(Z::Matrix{Float64}, order::Vector{Int}, W::Matrix{Float64})
    # Precompute node rows/cols
    rows = Vector{Int}(undef, 40)
    cols = Vector{Int}(undef, 40)
    for k in 1:40
        rows[k] = div(k - 1, 5)
        cols[k] = mod(k - 1, 5)
    end
    for t in 0:9999
        idx = order[t+1] + 1
        best = 1
        best_dist = Inf
        # find best, using a column (dimension vector) for each node
        for k in 1:40
            d2 = 0.0
            for d in 1:4
                diff = Z[idx, d] - W[d, k]
                d2 += diff * diff
            end
            if d2 < best_dist
                best_dist = d2
                best = k
            end
        end
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3 * (0.5 / 3)^(t / 9999)
        brow = rows[best]
        bcol = cols[best]
        inv = 1.0 / (2 * sigma^2)
        for k in 1:40
            d2grid = (rows[k] - brow)^2 + (cols[k] - bcol)^2
            factor = alpha * exp(-d2grid * inv)
            # vector update for whole column
            for d in 1:4
                W[d, k] += factor * (Z[idx, d] - W[d, k])
            end
        end
    end
    return W
end

function best_and_second(Z::Matrix{Float64}, Wsimple::Matrix{Float64}, flower::Int)
    # returns (best 0-based, second 0-based, best Euclidean distance)
    dists = Vector{Tuple{Float64,Int}}(undef, 40)
    for k in 1:40
        d2 = 0.0
        for d in 1:4
            diff = Z[flower, d] - Wsimple[k, d]
            d2 += diff * diff
        end
        dists[k] = (d2, k - 1)
    end
    sort!(dists)  # sorts by distance, then node number
    return dists[1][2], dists[2][2], sqrt(dists[1][1])
end

function main()
    test_indexing()

    Xraw, species = read_iris("iris.csv")
    Z = zscore(Xraw)
    start = read_indices("start.csv")
    order = read_indices("order.csv")
    @assert length(start) == 40
    @assert length(order) == 10000
    @assert size(Z) == (150, 4)

    Ws = train_simple(Z, order, init_simple(Z, start))
    Wf = train_fast(Z, order, init_fast(Z, start))

    # max_diff between versions (convert fast W[d,k] to [k,d])
    max_diff = 0.0
    for k in 1:40, d in 1:4
        max_diff = max(max_diff, abs(Ws[k, d] - Wf[d, k]))
    end

    # metrics with final (simple) weights
    best_nodes = Vector{Int}(undef, 150)
    qe_sum = 0.0
    te_count = 0
    for f in 1:150
        b, s, dist = best_and_second(Z, Ws, f)
        best_nodes[f] = b
        qe_sum += dist
        brow = div(b, 5); bcol = mod(b, 5)
        srow = div(s, 5); scol = mod(s, 5)
        if !(abs(srow - brow) <= 1 && abs(scol - bcol) <= 1)
            te_count += 1
        end
    end
    qe = qe_sum / 150
    te = te_count / 150
    nodes_used = length(Set(best_nodes))

    # purity: per node, max species count / 150 summed
    purity_num = 0
    for node in 0:39
        counts = Dict{String,Int}()
        for f in 1:150
            if best_nodes[f] == node
                counts[species[f]] = get(counts, species[f], 0) + 1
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
        for k in 1:40
            node = k - 1
            row = div(node, 5)
            col = mod(node, 5)
            @printf(io, "%d,%d,%d,%.17g,%.17g,%.17g,%.17g\n", node, row, col, Ws[k,1], Ws[k,2], Ws[k,3], Ws[k,4])
        end
    end

    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for f in 1:150
            println(io, "$(f-1),$(best_nodes[f])")
        end
    end

    # results.json (write manually, preserve numbers)
    open("results.json", "w") do io
        @printf(io, "{\"qe\": %.17g, \"te\": %.17g, \"nodes_used\": %d, \"purity\": %.17g, \"max_diff\": %.17g}\n", qe, te, nodes_used, purity, max_diff)
    end

    println("qe=$(qe) te=$(te) nodes_used=$(nodes_used) purity=$(purity) max_diff=$(max_diff)")
end

main()
