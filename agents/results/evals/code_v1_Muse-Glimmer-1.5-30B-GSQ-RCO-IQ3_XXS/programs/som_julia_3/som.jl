using Printf

const NROWS = 8
const NCOLS = 5
const NNODES = NROWS * NCOLS
const NFEAT = 4
const NFLOWERS = 150
const NSTEPS = 10000

# ---------- parsing ----------
function parse_iris(path)
    lines = readlines(path)
    X = zeros(Float64, NFEAT, NFLOWERS)
    species = Vector{String}(undef, NFLOWERS)
    for i in 1:NFLOWERS
        parts = split(lines[i + 1], ',')
        for d in 1:NFEAT
            X[d, i] = parse(Float64, strip(parts[d]))
        end
        species[i] = replace(strip(parts[5]), "\"" => "")
    end
    return X, species
end

function parse_int_list(path)
    lines = readlines(path)
    vals = Int[]
    for line in lines[2:end]
        s = strip(line)
        isempty(s) && continue
        push!(vals, parse(Int, s))
    end
    return vals
end

# ---------- z-score ----------
function zscore(X)
    Z = similar(X)
    for d in 1:NFEAT
        s = 0.0
        for i in 1:NFLOWERS
            s += X[d, i]
        end
        mean = s / NFLOWERS
        var = 0.0
        for i in 1:NFLOWERS
            var += (X[d, i] - mean)^2
        end
        std = sqrt(var / NFLOWERS)  # divide by n, not n-1
        for i in 1:NFLOWERS
            Z[d, i] = (X[d, i] - mean) / std
        end
    end
    return Z
end

# ---------- ordering test (3 x 4 pattern) ----------
function test_order()
    # Julia arrays are column-major: reshape(1:12, 3, 4) fills column 1 first.
    A = reshape(collect(1:12), 3, 4)
    @assert A[1, 1] == 1 && A[2, 1] == 2 && A[3, 1] == 3
    @assert A[1, 2] == 4 && A[2, 2] == 5 && A[3, 2] == 6
    @assert A[1, 4] == 10 && A[3, 4] == 12
    # Node mapping on a 3-row x 4-col grid: node k -> row = div(k, 4), col = mod(k, 4)
    for k in 0:11
        r = div(k, 4)
        c = mod(k, 4)
        @assert r >= 0 && r <= 2 && c >= 0 && c <= 3
        @assert r * 4 + c == k
    end
    # On the real 8 x 5 map:
    for k in 0:39
        r = div(k, NCOLS)
        c = mod(k, NCOLS)
        @assert r * NCOLS + c == k
        @assert r >= 0 && r <= 7 && c >= 0 && c <= 4
    end
    println("order test (3x4 pattern and node mapping): passed")
end

# ---------- initial weights ----------
function initial_weights(Z, start)
    W = zeros(Float64, NFEAT, NNODES)
    for k in 0:NNODES-1
        flower = start[k + 1]  # 0-based flower number
        for d in 1:NFEAT
            W[d, k + 1] = Z[d, flower + 1]
        end
    end
    return W
end

# ---------- simple version: plain loops ----------
function train_simple(Z, W0, order)
    W = copy(W0)
    for t in 0:NSTEPS-1
        x_idx = order[t + 1] + 1
        # best node: smallest squared distance, tie -> lower number (strict < keeps first)
        best = 0
        best_d2 = Inf
        for k in 0:NNODES-1
            d2 = 0.0
            for d in 1:NFEAT
                diff = Z[d, x_idx] - W[d, k + 1]
                d2 += diff * diff
            end
            if d2 < best_d2
                best_d2 = d2
                best = k
            end
        end
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3 * (0.5 / 3)^(t / 9999)
        brow = div(best, NCOLS)
        bcol = mod(best, NCOLS)
        for k in 0:NNODES-1
            krow = div(k, NCOLS)
            kcol = mod(k, NCOLS)
            dgrid2 = (krow - brow)^2 + (kcol - bcol)^2
            factor = alpha * exp(-dgrid2 / (2 * sigma^2))
            for d in 1:NFEAT
                W[d, k + 1] = W[d, k + 1] + factor * (Z[d, x_idx] - W[d, k + 1])
            end
        end
    end
    return W
end

# ---------- fast version: precomputed rows/cols and grid-distance matrix ----------
function train_fast(Z, W0, order)
    W = copy(W0)
    rows = Vector{Int}(undef, NNODES)
    cols = Vector{Int}(undef, NNODES)
    for k in 0:NNODES-1
        rows[k + 1] = div(k, NCOLS)
        cols[k + 1] = mod(k, NCOLS)
    end
    # D2[b+1, k+1] = squared grid distance between nodes b and k
    D2 = zeros(Float64, NNODES, NNODES)
    for b in 1:NNODES
        for k in 1:NNODES
            D2[b, k] = Float64((rows[k] - rows[b])^2 + (cols[k] - cols[b])^2)
        end
    end
    for t in 0:NSTEPS-1
        x_idx = order[t + 1] + 1
        best = 0
        best_d2 = Inf
        for k in 1:NNODES
            d2 = 0.0
            for d in 1:NFEAT
                diff = Z[d, x_idx] - W[d, k]
                d2 += diff * diff
            end
            if d2 < best_d2
                best_d2 = d2
                best = k - 1  # back to 0-based
            end
        end
        alpha = 0.5 * (0.01 / 0.5)^(t / 9999)
        sigma = 3 * (0.5 / 3)^(t / 9999)
        denom = 2 * sigma^2
        bidx = best + 1
        for k in 1:NNODES
            factor = alpha * exp(-D2[bidx, k] / denom)
            for d in 1:NFEAT
                W[d, k] = W[d, k] + factor * (Z[d, x_idx] - W[d, k])
            end
        end
    end
    return W
end

# ---------- metrics ----------
function best_and_second(Z, W)
    best = Vector{Int}(undef, NFLOWERS)
    second = Vector{Int}(undef, NFLOWERS)
    best_dist = Vector{Float64}(undef, NFLOWERS)
    for i in 1:NFLOWERS
        b = -1
        b_d2 = Inf
        s = -1
        s_d2 = Inf
        for k in 0:NNODES-1
            d2 = 0.0
            for d in 1:NFEAT
                diff = Z[d, i] - W[d, k + 1]
                d2 += diff * diff
            end
            if d2 < b_d2
                # previous best becomes a candidate for second
                if b >= 0 && b_d2 < s_d2
                    s_d2 = b_d2
                    s = b
                end
                b_d2 = d2
                b = k
            elseif d2 < s_d2
                s_d2 = d2
                s = k
            end
        end
        best[i] = b
        second[i] = s
        best_dist[i] = sqrt(b_d2)
    end
    return best, second, best_dist
end

function main()
    test_order()
    X, species = parse_iris("iris.csv")
    start = parse_int_list("start.csv")
    order = parse_int_list("order.csv")
    @assert length(start) == NNODES
    @assert length(order) == NSTEPS
    Z = zscore(X)
    W0 = initial_weights(Z, start)

    W_simple = train_simple(Z, W0, order)
    W_fast = train_fast(Z, W0, order)

    max_diff = 0.0
    for d in 1:NFEAT, k in 1:NNODES
        max_diff = max(max_diff, abs(W_simple[d, k] - W_fast[d, k]))
    end
    println("max_diff between simple and fast: ", max_diff)

    W = W_fast
    best, second, best_dist = best_and_second(Z, W)

    qe = sum(best_dist) / NFLOWERS

    te_count = 0
    for i in 1:NFLOWERS
        b = best[i]; s = second[i]
        if abs((div(b, NCOLS)) - (div(s, NCOLS))) > 1 || abs((mod(b, NCOLS)) - (mod(s, NCOLS))) > 1
            te_count += 1
        end
    end
    te = te_count / NFLOWERS

    nodes_used = length(Set(best))

    # purity: per node, most frequent species among assigned flowers
    uniq_species = unique(species)
    pure_count = 0
    for k in 0:NNODES-1
        counts = Dict{String, Int}()
        for i in 1:NFLOWERS
            if best[i] == k
                counts[species[i]] = get(counts, species[i], 0) + 1
            end
        end
        if !isempty(counts)
            pure_count += maximum(values(counts))
        end
    end
    purity = pure_count / NFLOWERS

    # weights.csv
    open("weights.csv", "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:NNODES-1
            vals = [@sprintf("%.15g", W[d, k + 1]) for d in 1:NFEAT]
            println(io, "$(k),$(div(k, NCOLS)),$(mod(k, NCOLS)),$(join(vals, ","))")
        end
    end

    open("nodes.csv", "w") do io
        println(io, "flower,node")
        for i in 1:NFLOWERS
            println(io, "$(i - 1),$(best[i])")
        end
    end

    open("results.json", "w") do io
        println(io, "{")
        println(io, "  \"qe\": $(@sprintf("%.15g", qe)),")
        println(io, "  \"te\": $(@sprintf("%.15g", te)),")
        println(io, "  \"nodes_used\": $nodes_used,")
        println(io, "  \"purity\": $(@sprintf("%.15g", purity)),")
        println(io, "  \"max_diff\": $(@sprintf("%.15g", max_diff))")
        println(io, "}")
    end

    println("qe=", qe, " te=", te, " nodes_used=", nodes_used, " purity=", purity)
end

main()
