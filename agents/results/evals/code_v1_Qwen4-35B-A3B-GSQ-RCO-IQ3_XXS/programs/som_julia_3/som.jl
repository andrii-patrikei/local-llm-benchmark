# =============================================================================
#  som.jl -- self-organizing map (Kohonen) for the iris data
#  standard library only, double precision.
#
#  node k (0 .. 39) lies in row k div 5, column k mod 5
#  (checked on a small 3 x 4 pattern first, see test_order.jl)
#
#  run with:  julia -t 4 som.jl
# =============================================================================

using Printf

const NROW = 8          # rows of the map
const NCOL = 5          # columns of the map
const NNODE = NROW * NCOL      # 40
const NFEAT = 4         # measured variables
const NSTEP = 10000     # training steps, t = 0 .. 9999
const NFLOW = 150       # flowers

# ---------------------------------------------------------------- readers ---
function read_iris(path::String)
    X = Matrix{Float64}(undef, NFLOW, NFEAT)
    species = Vector{String}(undef, NFLOW)
    n = 0
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        parts = split(s, ',')
        tok = replace(strip(parts[1]), "\"" => "")
        if tryparse(Float64, tok) === nothing
            continue                    # header line
        end
        n == NFLOW && error("iris.csv has more than $(NFLOW) rows")
        for j in 1:NFEAT
            X[n+1, j] = parse(Float64, strip(parts[j]))
        end
        species[n+1] = replace(strip(parts[NFEAT+1]), "\"" => "")
        n += 1
    end
    n == NFLOW || error("iris.csv has $(n) data rows, expected $(NFLOW)")
    return X, species
end

function read_indices(path::String)
    idx = Vector{Int}()
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        v = tryparse(Int, s)
        v === nothing && continue        # header "flower"
        0 <= v < NFLOW || error("row number $(v) outside 0 .. $(NFLOW-1)")
        push!(idx, v + 1)                # 1-based line number in iris.csv
    end
    return idx
end

# ------------------------------------------------------------ z-scoring -----
# x -> (x - mean) / std, std divided by n = 150 (not n - 1)
function zscore(X::Matrix{Float64})
    n = size(X, 1)
    Z = Matrix{Float64}(undef, n, size(X, 2))
    for j in 1:size(X, 2)
        mu = 0.0
        for i in 1:n
            mu += X[i, j]
        end
        mu /= n
        s2 = 0.0
        for i in 1:n
            d = X[i, j] - mu
            s2 += d * d
        end
        sd = sqrt(s2 / n)
        for i in 1:n
            Z[i, j] = (X[i, j] - mu) / sd
        end
    end
    return Z
end

# ------------------------------------------------------- node bookkeeping ---
function row_of(k::Int)
    return div(k, NCOL)
end
function col_of(k::Int)
    return mod(k, NCOL)
end
function grid_d2(k::Int, b::Int)
    dr = row_of(k) - row_of(b)
    dc = col_of(k) - col_of(b)
    return Float64(dr * dr + dc * dc)
end
function is_neighbour(k::Int, b::Int)
    return abs(row_of(k) - row_of(b)) <= 1 && abs(col_of(k) - col_of(b)) <= 1
end

# --------------------------------------------------------------- schedules --
function alpha_at(t::Int)
    e = t / (NSTEP - 1)
    return 0.5 * (0.01 / 0.5)^e
end
function sigma_at(t::Int)
    e = t / (NSTEP - 1)
    return 3 * (0.5 / 3)^e
end

# ------------------------------------------- version 1: plain nested loops --
# weights stored node-major in a flat vector: node k, feature j -> 4*k+j (1-based flat index)
function train_simple(Z::Matrix{Float64}, start_idx::Vector{Int}, order::Vector{Int})
    W = zeros(Float64, NFEAT * NNODE)
    for k in 0:NNODE-1
        f = start_idx[k+1]
        for j in 1:NFEAT
            W[NFEAT * k + j] = Z[f, j]
        end
    end
    for t in 0:NSTEP-1
        alpha = alpha_at(t)
        sigma = sigma_at(t)
        two_s2 = 2.0 * sigma * sigma
        f = order[t+1]
        # best matching unit: smallest squared distance, ties -> lower node
        b = 0
        bestd = Inf
        for k in 0:NNODE-1
            d = 0.0
            for j in 1:NFEAT
                dd = Z[f, j] - W[NFEAT * k + j]
                d += dd * dd
            end
            if d < bestd
                bestd = d
                b = k
            end
        end
        # update every node
        for k in 0:NNODE-1
            coef = alpha * exp(-grid_d2(k, b) / two_s2)
            for j in 1:NFEAT
                i = NFEAT * k + j
                W[i] += coef * (Z[f, j] - W[i])
            end
        end
    end
    return W
end

# ------------------------------------------- version 2: vectorised / fast --
# Same arithmetic as version 1, but the grid distances come from a precomputed
# table and the whole 40 x 4 weight matrix is updated with one broadcast.
# (Julia broadcasts a vector against the leading dimension of a matrix, so the
#  map is stored node-major: row k+1 of W is node k.)
function train_fast(Z::Matrix{Float64}, start_idx::Vector{Int}, order::Vector{Int})
    # D2[k+1, b+1] = squared grid distance between node k and node b
    D2 = Matrix{Float64}(undef, NNODE, NNODE)
    for b in 0:NNODE-1, k in 0:NNODE-1
        D2[k+1, b+1] = grid_d2(k, b)
    end
    W = zeros(Float64, NNODE, NFEAT)          # row k+1 holds node k
    for k in 0:NNODE-1
        for j in 1:NFEAT
            W[k+1, j] = Z[start_idx[k+1], j]
        end
    end
    dists = Vector{Float64}(undef, NNODE)
    xrow = Matrix{Float64}(undef, 1, NFEAT)   # the flower as a row
    for t in 0:NSTEP-1
        alpha = alpha_at(t)
        sigma = sigma_at(t)
        two_s2 = 2.0 * sigma * sigma
        f = order[t+1]
        for j in 1:NFEAT
            xrow[1, j] = Z[f, j]
        end
        # best matching unit: same sequential accumulation as version 1
        for k in 1:NNODE
            d = 0.0
            for j in 1:NFEAT
                dd = xrow[1, j] - W[k, j]
                d += dd * dd
            end
            dists[k] = d
        end
        b = argmin(dists) - 1                 # argmin returns the lowest index
        # neighbourhood gain for all 40 nodes at once
        g = alpha .* exp.(-D2[:, b+1] ./ two_s2)
        W .+= g .* (xrow .- W)
    end
    return W
end

# ------------------------------------------------------------- assignments --
# W is node-major (row k+1 is node k).  best and second best node of every
# flower, plus the best squared distance
function assign_nodes(W::Matrix{Float64}, Z::Matrix{Float64})
    nf = size(Z, 1)
    best = Vector{Int}(undef, nf)
    second = Vector{Int}(undef, nf)
    dbest = Vector{Float64}(undef, nf)
    for i in 1:nf
        b1 = 0
        d1 = Inf
        b2 = 0
        d2v = Inf
        for k in 0:NNODE-1
            d = 0.0
            for j in 1:NFEAT
                dd = Z[i, j] - W[k+1, j]
                d += dd * dd
            end
            if d < d1
                d2v = d1
                b2 = b1
                d1 = d
                b1 = k
            elseif d < d2v
                d2v = d
                b2 = k
            end
        end
        best[i] = b1
        second[i] = b2
        dbest[i] = d1
    end
    return best, second, dbest
end

# ------------------------------------------------------------------ output ---
function write_weights(path::String, W::Matrix{Float64})
    open(path, "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:NNODE-1
            print(io, "$(k),$(row_of(k)),$(col_of(k))")
            for j in 1:NFEAT
                print(io, ",", @sprintf("%.12e", W[k+1, j]))
            end
            println(io)
        end
    end
end

function write_nodes(path::String, best::Vector{Int})
    open(path, "w") do io
        println(io, "flower,node")
        for i in 1:length(best)
            println(io, "$(i-1),$(best[i])")
        end
    end
end

function write_results(path::String, qe, te, nodes_used, purity, max_diff)
    open(path, "w") do io
        println(io, "{\"qe\": $(qe), \"te\": $(te), \"nodes_used\": $(nodes_used), ",
                    "\"purity\": $(purity), \"max_diff\": $(max_diff)}")
    end
end

# -------------------------------------------------------------------- main ---
function main()
    X, species = read_iris("iris.csv")
    start_idx = read_indices("start.csv")
    order = read_indices("order.csv")
    length(start_idx) == NNODE || error("start.csv has $(length(start_idx)) rows")
    length(order) == NSTEP || error("order.csv has $(length(order)) rows")

    Z = zscore(X)

    Ws = train_simple(Z, start_idx, order)            # version 1
    Wf = train_fast(Z, start_idx, order)              # version 2

    max_diff = 0.0
    for k in 0:NNODE-1, j in 1:NFEAT
        d = abs(Ws[NFEAT * k + j] - Wf[k+1, j])
        max_diff = max(max_diff, d)
    end

    # quality measures from the final weights
    best, second, dbest = assign_nodes(Wf, Z)

    qe = 0.0
    for i in 1:NFLOW
        qe += sqrt(dbest[i])
    end
    qe /= NFLOW

    nbad = 0
    used = falses(NNODE)
    for i in 1:NFLOW
        if !is_neighbour(best[i], second[i])
            nbad += 1
        end
        used[best[i]+1] = true
    end
    te = nbad / NFLOW
    nodes_used = count(used)

    # purity: majority species of the node of every flower
    counts = zeros(Int, NNODE, 3)
    sp_id = Dict("setosa" => 1, "versicolor" => 2, "virginica" => 3)
    for i in 1:NFLOW
        haskey(sp_id, species[i]) || error("unknown species $(species[i])")
        counts[best[i]+1, sp_id[species[i]]] += 1
    end
    n_pure = 0
    for k in 0:NNODE-1
        n_pure += maximum(@view counts[k+1, :])
    end
    purity = n_pure / NFLOW

    write_weights("weights.csv", Wf)
    write_nodes("nodes.csv", best)
    write_results("results.json", qe, te, nodes_used, purity, max_diff)

    println("qe         = ", qe)
    println("te         = ", te)
    println("nodes_used = ", nodes_used)
    println("purity     = ", purity)
    println("max_diff   = ", max_diff)
end

main()