# som.jl -- self-organizing map (Kohonen SOM) for the iris data.
# Double precision, Julia standard library only.
#
#   julia -t 4 som.jl
#
# writes: weights.csv, nodes.csv, results.json

using Printf

const ROWS   = 8
const COLS   = 5
const NNODES = ROWS * COLS          # 40
const NFLOW  = 150
const NFEAT  = 4
const NSTEPS = 10000
const ALPHA0 = 0.5
const ALPHA1 = 0.01
const SIGMA0 = 3.0
const SIGMA1 = 0.5

# ---------------------------------------------------------------- helpers --
"row of node k of a ROWS x COLS map (node k sits in row k div COLS)."
node_row(k::Int) = div(k, COLS)

"column of node k of a ROWS x COLS map (node k sits in column k mod COLS)."
node_col(k::Int) = rem(k, COLS)

"check that the row/column mapping and Julia's column-major storage agree."
function test_layout()
    ok = true
    A = [1 2 3 4; 5 6 7 8; 9 10 11 12]        # 3 rows, 4 columns
    # Julia stores column by column: linear order is 1,5,9,2,6,10,3,7,11,4,8,12
    lin = collect(vec(A))
    if lin != [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12]
        ok = false; println("  FAIL: linear order ", lin)
    end
    if A[1, 1] != 1 || A[2, 3] != 7 || A[3, 4] != 12 || A[3, 1] != 9
        ok = false; println("  FAIL: element access")
    end
    # fill a 3 x 4 toy map with node numbers using node k -> (k div 4, k mod 4)
    toy = zeros(Int, 3, 4)
    for k in 0:11
        r = div(k, 4); c = k - 4 * r
        toy[r + 1, c + 1] = k
    end
    expected = [0 1 2 3; 4 5 6 7; 8 9 10 11]
    if toy != expected
        ok = false; println("  FAIL: toy map\n", toy)
    end
    # the real map, node -> cell of the 8 x 5 grid
    grid = zeros(Int, ROWS, COLS)
    for k in 0:NNODES-1
        grid[node_row(k) + 1, node_col(k) + 1] = k
    end
    if grid[1, 1] != 0 || grid[1, 4] != 3 || grid[2, 1] != 5 || grid[8, 5] != 39
        ok = false; println("  FAIL: 8x5 grid\n", grid)
    end
    println("layout test (3x4 pattern and 8x5 map): ", ok ? "PASS" : "FAIL")
    ok || error("layout test failed")
    return ok
end

# ------------------------------------------------------------------- input --
"read iris.csv: returns (NFLOW x NFEAT measurements, species of each flower)."
function read_iris(path::String)
    X = zeros(Float64, NFLOW, NFEAT)
    species = Vector{String}(undef, NFLOW)
    n = 0
    first = true
    for line in eachline(path)
        isempty(line) && continue
        if first                     # header row
            first = false
            continue
        end
        parts = split(chop(line; head = (endswith(line, "\r") ? 1 : 0)), ',')
        length(parts) == 5 || error("bad line: " * line)
        n += 1
        for j in 1:NFEAT
            X[n, j] = parse(Float64, strip(parts[j]))
        end
        species[n] = strip(replace(parts[5], '"' => ""))
    end
    n == NFLOW || error("expected $NFLOW flowers, read $n")
    return X, species
end

"read a file whose header is one word and whose body is row numbers."
function read_indices(path::String, expected::Int)
    v = Vector{Int}(undef, expected)
    n = 0
    for line in eachline(path)
        isempty(line) && continue
        s = strip(line)
        isempty(s) && continue
        if n == 0                 # header word
            n += 1
            continue
        end
        n > expected && error("too many rows in " * path)
        v[n] = parse(Int, s)
        n += 1
    end
    n - 1 == expected || error("$path: expected $expected numbers, found $(n - 1)")
    return v
end

# ------------------------------------------------------------ preprocessing --
"z-score every measurement: (x - mean) / std, std divided by n (not n - 1)."
function zscore(X::Matrix{Float64})
    n, p = size(X)
    Z = zeros(Float64, n, p)
    for j in 1:p
        s = 0.0
        for i in 1:n
            s += X[i, j]
        end
        mu = s / n
        ss = 0.0
        for i in 1:n
            d = X[i, j] - mu
            ss += d * d
        end
        sd = sqrt(ss / n)
        for i in 1:n
            Z[i, j] = (X[i, j] - mu) / sd
        end
    end
    return Z
end

"D2[b+1, k+1] = squared grid distance between node b and node k."
function d2_matrix()
    D = zeros(Float64, NNODES, NNODES)
    for b in 0:NNODES-1
        for k in 0:NNODES-1
            dr = node_row(b) - node_row(k)
            dc = node_col(b) - node_col(k)
            D[b + 1, k + 1] = Float64(dr * dr + dc * dc)
        end
    end
    return D
end

"the learning rate and width of step t (t = 0 .. NSTEPS-1)."
function schedule(t::Int)
    frac = t / (NSTEPS - 1)
    alpha = ALPHA0 * (ALPHA1 / ALPHA0)^frac
    sigma = SIGMA0 * (SIGMA1 / SIGMA0)^frac
    return alpha, sigma
end

# ------------------------------------------------------------------ training --
"simple version: plain loops only."
function train_simple(X::Matrix{Float64}, W::Matrix{Float64}, order::Vector{Int})
    for t in 0:NSTEPS-1
        idx = order[t + 1] + 1
        x1 = X[idx, 1]; x2 = X[idx, 2]; x3 = X[idx, 3]; x4 = X[idx, 4]
        alpha, sigma = schedule(t)
        # best matching unit, ties go to the lower node number
        b = 0
        bd = Inf
        for k in 0:NNODES-1
            d1 = x1 - W[1, k + 1]; d = d1 * d1
            d2 = x2 - W[2, k + 1]; d += d2 * d2
            d3 = x3 - W[3, k + 1]; d += d3 * d3
            d4 = x4 - W[4, k + 1]; d += d4 * d4
            if d < bd
                bd = d
                b = k
            end
        end
        br = node_row(b)
        bc = node_col(b)
        for k in 0:NNODES-1
            dr = node_row(k) - br
            dc = node_col(k) - bc
            d2 = Float64(dr * dr + dc * dc)
            h = alpha * exp(-d2 / (2 * sigma^2))
            W[1, k + 1] += h * (x1 - W[1, k + 1])
            W[2, k + 1] += h * (x2 - W[2, k + 1])
            W[3, k + 1] += h * (x3 - W[3, k + 1])
            W[4, k + 1] += h * (x4 - W[4, k + 1])
        end
    end
    return W
end

"fast version: the same arithmetic, vectorised with preallocated buffers."
function train_fast(X::Matrix{Float64}, W::Matrix{Float64}, order::Vector{Int})
    n = NNODES
    D = d2_matrix()
    sq = zeros(Float64, NFEAT, n)
    d2v = zeros(Float64, n)
    hrow = zeros(Float64, 1, n)
    xcol = zeros(Float64, NFEAT, 1)
    for t in 0:NSTEPS-1
        idx = order[t + 1] + 1
        alpha, sigma = schedule(t)
        c = 2 * sigma^2
        fill!(d2v, 0.0)
        for i in 1:NFEAT
            xi = X[idx, i]
            sq[i, :] .= (W[i, :] .- xi) .^ 2
            d2v .+= sq[i, :]
        end
        b = argmin(d2v) - 1                 # first minimum = lowest node number
        for i in 1:NFEAT
            xcol[i, 1] = X[idx, i]
        end
        hrow[1, :] .= exp.(-view(D, b + 1, :) ./ c) .* alpha
        W .+= hrow .* (xcol .- W)
    end
    return W
end

# ----------------------------------------------------------------- quality --
"best node of every flower, given the final weights."
function best_nodes(X::Matrix{Float64}, W::Matrix{Float64})
    bn = Vector{Int}(undef, NFLOW)
    for i in 1:NFLOW
        b = 0
        bd = Inf
        for k in 0:NNODES-1
            d = 0.0
            for j in 1:NFEAT
                dd = X[i, j] - W[j, k + 1]
                d += dd * dd
            end
            if d < bd
                bd = d
                b = k
            end
        end
        bn[i] = b
    end
    return bn
end

"mean Euclidean distance from a flower to its best node."
function quantization_error(X::Matrix{Float64}, W::Matrix{Float64}, bn::Vector{Int})
    s = 0.0
    for i in 1:NFLOW
        d = 0.0
        for j in 1:NFEAT
            dd = X[i, j] - W[j, bn[i] + 1]
            d += dd * dd
        end
        s += sqrt(d)
    end
    return s / NFLOW
end

"is node a of the same or an adjacent cell as node b (diagonals count)?"
function neighbours(a::Int, b::Int)
    return abs(node_row(a) - node_row(b)) <= 1 && abs(node_col(a) - node_col(b)) <= 1
end

"share of flowers whose best and second best node are not neighbours."
function topological_error(X::Matrix{Float64}, W::Matrix{Float64})
    bad = 0
    for i in 1:NFLOW
        b1 = -1; b2 = -1
        d1 = Inf; d2 = Inf
        for k in 0:NNODES-1
            d = 0.0
            for j in 1:NFEAT
                dd = X[i, j] - W[j, k + 1]
                d += dd * dd
            end
            if d < d1
                d2 = d1; b2 = b1
                d1 = d; b1 = k
            elseif d < d2
                d2 = d; b2 = k
            end
        end
        neighbours(b1, b2) || (bad += 1)
    end
    return bad / NFLOW
end

"number of nodes that are the best node of at least one flower."
function nodes_used(bn::Vector{Int})
    seen = falses(NNODES)
    for i in 1:NFLOW
        seen[bn[i] + 1] = true
    end
    return count(seen)
end

"share of flowers that belong to the most frequent species of their node."
function purity(bn::Vector{Int}, species::Vector{String})
    counts = [Dict{String, Int}() for _ in 1:NFLOW]
    for i in 1:NFLOW
        d = counts[bn[i] + 1]
        d[species[i]] = get(d, species[i], 0) + 1
    end
    good = 0
    for i in 1:NFLOW
        d = counts[bn[i] + 1]
        best = ""
        bestc = -1
        for s in sort(collect(keys(d)))          # alphabetical tie break
            if d[s] > bestc
                bestc = d[s]
                best = s
            end
        end
        species[i] == best && (good += 1)
    end
    return good / NFLOW
end

# ------------------------------------------------------------------ output --
"weights.csv: node,row,col,w1,w2,w3,w4 for node 0 .. 39."
function write_weights(path::String, W::Matrix{Float64})
    open(path, "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:NNODES-1
            print(io, "$k,$(node_row(k)),$(node_col(k))")
            for j in 1:NFEAT
                print(io, ",", @sprintf("%.17g", W[j, k + 1]))
            end
            println(io)
        end
    end
end

"nodes.csv: flower,node for flower 0 .. 149."
function write_nodes(path::String, bn::Vector{Int})
    open(path, "w") do io
        println(io, "flower,node")
        for i in 0:NFLOW-1
            println(io, "$i,$(bn[i + 1])")
        end
    end
end

"results.json with the five requested numbers."
function write_results(path::String, qe::Float64, te::Float64, nu::Int,
                       pu::Float64, md::Float64)
    open(path, "w") do io
        println(io, "{\"qe\": ", qe, ", \"te\": ", te,
                    ", \"nodes_used\": ", nu, ", \"purity\": ", pu,
                    ", \"max_diff\": ", md, "}")
    end
end

# -------------------------------------------------------------------- main --
function main()
    test_layout()
    Xraw, species = read_iris("iris.csv")
    start = read_indices("start.csv", NNODES)
    order = read_indices("order.csv", NSTEPS)
    X = zscore(Xraw)

    W1 = zeros(Float64, NFEAT, NNODES)
    for k in 0:NNODES-1
        i = start[k + 1] + 1          # start numbers count the flowers from 0
        for j in 1:NFEAT
            W1[j, k + 1] = X[i, j]
        end
    end
    W2 = copy(W1)

    train_simple(X, W1, order)
    train_fast(X, W2, order)

    maxdiff = 0.0
    for j in 1:NFEAT, k in 1:NNODES
        maxdiff = max(maxdiff, abs(W1[j, k] - W2[j, k]))
    end

    bn = best_nodes(X, W1)
    qe = quantization_error(X, W1, bn)
    te = topological_error(X, W1)
    nu = nodes_used(bn)
    pu = purity(bn, species)

    write_weights("weights.csv", W1)
    write_nodes("nodes.csv", bn)
    write_results("results.json", qe, te, nu, pu, maxdiff)

    println("simple vs fast, largest weight difference: ", maxdiff)
    @printf("qe = %.12f\n", qe)
    @printf("te = %.12f\n", te)
    println("nodes_used = ", nu)
    @printf("purity = %.12f\n", pu)
end

main()