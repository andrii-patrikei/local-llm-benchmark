using Printf

const NROWS = 8
const NCOLS = 5
const NNODES = NROWS * NCOLS  # 40
const NSTEPS = 10000

# Julia stores arrays column by column: reshape(1:12, (3,4)) fills down the
# first column first, so M[1,:] == [1,4,7,10]. We store weights as
# W[dim, node] (dim=1..4, node=1..40) and check this explicitly.
function test_layout()
    M = reshape(collect(1:12), (3, 4))
    @assert M[1, 1] == 1 && M[2, 1] == 2 && M[3, 1] == 3
    @assert M[1, 2] == 4 && M[2, 2] == 5 && M[3, 2] == 6
    @assert M[1, 4] == 10 && M[2, 4] == 11 && M[3, 4] == 12
    @assert M[1, :] == [1, 4, 7, 10]
    println("layout test passed: column-major (3x4 pattern checked)")
end

function strip_quotes(s::AbstractString)
    t = strip(s)
    if startswith(t, "\"") && endswith(t, "\"") && length(t) >= 2
        return t[2:end-1]
    end
    return String(t)
end

function parse_csv_line(line::AbstractString)
    parts = split(line, ',')
    return [strip_quotes(p) for p in parts]
end

function read_iris(path::AbstractString)
    lines = readlines(path)
    @assert lines[1] == "\"Sepal.Length\",\"Sepal.Width\",\"Petal.Length\",\"Petal.Width\",\"Species\""
    n = length(lines) - 1
    X = zeros(Float64, 4, n)
    species = Vector{String}(undef, n)
    for i in 1:n
        fields = parse_csv_line(lines[i + 1])
        @assert length(fields) == 5
        for d in 1:4
            X[d, i] = parse(Float64, fields[d])
        end
        species[i] = fields[5]
    end
    return X, species
end

function read_indices(path::AbstractString)
    lines = readlines(path)
    @assert lines[1] == "flower"
    return [parse(Int, strip(l)) for l in lines[2:end]]
end

function zscore(X::Matrix{Float64})
    n = size(X, 2)
    Z = zeros(Float64, 4, n)
    for d in 1:4
        mean = 0.0
        for i in 1:n
            mean += X[d, i]
        end
        mean /= n
        var = 0.0
        for i in 1:n
            var += (X[d, i] - mean)^2
        end
        var /= n  # divide by n, not n-1
        sd = sqrt(var)
        for i in 1:n
            Z[d, i] = (X[d, i] - mean) / sd
        end
    end
    return Z
end

# Node k (0-based) -> row = k div 5, col = k mod 5. Julia index = k+1.
row_of(k0::Int) = div(k0, NCOLS)
col_of(k0::Int) = rem(k0, NCOLS)

function initial_weights(Z::Matrix{Float64}, start::Vector{Int})
    W = zeros(Float64, 4, NNODES)
    for k in 0:(NNODES - 1)
        flower = start[k + 1]  # 0-based flower number
        for d in 1:4
            W[d, k + 1] = Z[d, flower + 1]
        end
    end
    return W
end

function best_node(W::Matrix{Float64}, x::AbstractVector{Float64})
    best = 1
    best_dist = Inf
    for k in 1:NNODES
        dist = 0.0
        for d in 1:4
            diff = x[d] - W[d, k]
            dist += diff * diff
        end
        if dist < best_dist  # strict: ties keep the lower node number
            best_dist = dist
            best = k
        end
    end
    return best, best_dist
end

function train_simple(Z::Matrix{Float64}, start::Vector{Int}, order::Vector{Int})
    W = initial_weights(Z, start)
    for t in 0:(NSTEPS - 1)
        flower = order[t + 1]
        x = [Z[d, flower + 1] for d in 1:4]
        b, _ = best_node(W, x)
        b0 = b - 1
        frac = t / 9999
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        for k in 1:NNODES
            k0 = k - 1
            d2 = (row_of(k0) - row_of(b0))^2 + (col_of(k0) - col_of(b0))^2
            g = exp(-d2 / (2 * sigma^2))
            for d in 1:4
                W[d, k] = W[d, k] + alpha * g * (x[d] - W[d, k])
            end
        end
    end
    return W
end

function train_fast(Z::Matrix{Float64}, start::Vector{Int}, order::Vector{Int})
    W = initial_weights(Z, start)
    # Precompute grid squared distances D2[k, b] (Julia 1-based indices).
    D2 = zeros(Float64, NNODES, NNODES)
    for k in 0:(NNODES - 1)
        for b in 0:(NNODES - 1)
            D2[k + 1, b + 1] = (row_of(k) - row_of(b))^2 + (col_of(k) - col_of(b))^2
        end
    end
    for t in 0:(NSTEPS - 1)
        flower = order[t + 1]
        x = @view Z[:, flower + 1]  # length-4 view, no copy
        b, _ = best_node(W, x)
        frac = t / 9999
        alpha = 0.5 * (0.01 / 0.5)^frac
        sigma = 3.0 * (0.5 / 3.0)^frac
        # Vectorised kernel for all nodes; elementwise operations identical
        # to the simple version (alpha * g * (x - w)).
        g = exp.(-D2[:, b] ./ (2 * sigma^2))
        # W .+ (alpha .* g) .* (x .- W)  -- same per-element formula.
        # Do it dim by dim to keep W[dim, k] indexing explicit.
        for d in 1:4
            W[d, :] .+= (alpha .* g) .* (x[d] .- W[d, :])
        end
    end
    return W
end

# For one flower return (best, second_best, best_dist_sq).
function best_and_second(W::Matrix{Float64}, x::AbstractVector{Float64})
    # Order candidates by (distance, node number); take first two.
    dists = Vector{Float64}(undef, NNODES)
    for k in 1:NNODES
        dist = 0.0
        for d in 1:4
            diff = x[d] - W[d, k]
            dist += diff * diff
        end
        dists[k] = dist
    end
    best = 1
    for k in 2:NNODES
        if dists[k] < dists[best]
            best = k
        end
    end
    second = -1
    second_dist = Inf
    for k in 1:NNODES
        if k == best
            continue
        end
        if dists[k] < second_dist
            second_dist = dists[k]
            second = k
        end
    end
    return best, second, dists[best]
end

function compute_metrics(W::Matrix{Float64}, Z::Matrix{Float64}, species::Vector{String})
    n = size(Z, 2)
    bests = Vector{Int}(undef, n)
    qe_sum = 0.0
    te_count = 0
    for i in 1:n
        x = [Z[d, i] for d in 1:4]
        b, s, d2 = best_and_second(W, x)
        bests[i] = b - 1  # back to 0-based node number
        qe_sum += sqrt(d2)
        if abs(row_of(b - 1) - row_of(s - 1)) > 1 || abs(col_of(b - 1) - col_of(s - 1)) > 1
            te_count += 1
        end
    end
    qe = qe_sum / n
    te = te_count / n
    nodes_used = length(Set(bests))

    # Purity: for each node, count species; winner = first species in
    # order of first appearance in the dataset with the strictly largest
    # count (ties: only the first such species counts).
    order_species = Vector{String}()
    for s in species
        if !(s in order_species)
            push!(order_species, s)
        end
    end
    correct = 0
    for k in 0:(NNODES - 1)
        counts = Dict{String, Int}()
        for i in 1:n
            if bests[i] == k
                counts[species[i]] = get(counts, species[i], 0) + 1
            end
        end
        if isempty(counts)
            continue
        end
        winner = ""
        best_count = -1
        for s in order_species
            c = get(counts, s, 0)
            if c > best_count
                best_count = c
                winner = s
            end
        end
        for i in 1:n
            if bests[i] == k && species[i] == winner
                correct += 1
            end
        end
    end
    purity = correct / n
    return qe, te, nodes_used, purity, bests
end

function main()
    test_layout()
    println("before training: weights not yet computed")
    X, species = read_iris("iris.csv")
    start = read_indices("start.csv")
    order = read_indices("order.csv")
    @assert length(X[1, :]) == 150 && length(start) == 40 && length(order) == 10000
    Z = zscore(X)
    println("z-scored data ready: size(Z) = ", size(Z))

    W_simple = train_simple(Z, start, order)
    println("simple training done")
    W_fast = train_fast(Z, start, order)
    println("fast training done")

    max_diff = 0.0
    for k in 1:NNODES
        for d in 1:4
            max_diff = max(max_diff, abs(W_simple[d, k] - W_fast[d, k]))
        end
    end
    println("max_diff between versions: ", max_diff)

    # Use the fast (identical) final weights.
    W = W_fast
    qe, te, nodes_used, purity, bests = compute_metrics(W, Z, species)
    println("after training: qe=", qe, " te=", te, " nodes_used=", nodes_used, " purity=", purity)

    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:(NNODES - 1)
            @printf(io, "%d,%d,%d,%.15g,%.15g,%.15g,%.15g\n",
                   k, row_of(k), col_of(k),
                   W[1, k + 1], W[2, k + 1], W[3, k + 1], W[4, k + 1])
        end
    end

    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for f in 0:149
            println(io, "$f,$(bests[f + 1])")
        end
    end

    open("results.json", "w") do io
        @printf(io, "{\"qe\": %.15g, \"te\": %.15g, \"nodes_used\": %d, \"purity\": %.15g, \"max_diff\": %.15g}\n",
               qe, te, nodes_used, purity, max_diff)
    end
    println("wrote weights.csv, nodes.csv, results.json")
end

main()
