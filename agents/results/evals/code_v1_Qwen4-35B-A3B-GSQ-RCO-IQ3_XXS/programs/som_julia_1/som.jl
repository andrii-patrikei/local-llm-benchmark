# som.jl -- self-organizing map (Kohonen) on the iris data.
# Julia standard library only.  Run with:  julia -t 4 som.jl
using Printf

const NROWS   = 8
const NCOLS   = 5
const NNODES  = NROWS * NCOLS      # 40
const NFEAT   = 4
const NSTEPS  = 10000
const ALPHA0  = 0.5
const ALPHA1  = 0.01
const SIGMA0  = 3.0
const SIGMA1  = 0.5

# ----------------------------------------------------------------- reading
function read_iris(path::String)
    X = Vector{Vector{Float64}}()
    species = Vector{String}()
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        startswith(replace(s, '"'), "Sepal") && continue   # header
        p = split(s, ',')
        length(p) >= 5 || continue
        push!(X, [parse(Float64, strip(p[j])) for j in 1:NFEAT])
        push!(species, replace(strip(p[5]), '"' => ""))
    end
    return X, species
end

function read_indices(path::String)
    idx = Int[]
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        startswith(replace(s, '"'), "flower") && continue  # header
        push!(idx, parse(Int, s))
    end
    return idx
end

# ----------------------------------------------------------------- z-score
function zscore(X::Vector{Vector{Float64}}, nf::Int)
    n = length(X)
    mu = zeros(Float64, nf)
    sd = zeros(Float64, nf)
    for i in 1:n, j in 1:nf
        mu[j] += X[i][j]
    end
    for j in 1:nf
        mu[j] /= n
    end
    for i in 1:n, j in 1:nf
        d = X[i][j] - mu[j]
        sd[j] += d * d
    end
    for j in 1:nf
        sd[j] = sqrt(sd[j] / n)                      # divide by n, not by n - 1
    end
    Z = [Vector{Float64}(undef, nf) for _ in 1:n]
    for i in 1:n, j in 1:nf
        Z[i][j] = (X[i][j] - mu[j]) / sd[j]
    end
    return Z
end

# ----------------------------------------------------------------- helpers
function decay(t::Int, a0::Float64, a1::Float64, steps::Int)
    return a0 * (a1 / a0)^(t / (steps - 1))
end

# best node: smallest squared distance, equal distances go to the lower number
function best_node!(W::Vector{Vector{Float64}}, x::Vector{Float64},
                    d2buf::Vector{Float64}, nf::Int, nn::Int)
    bi = 0
    bd = Inf64
    for k in 0:nn-1
        s = 0.0
        for j in 1:nf
            df = x[j] - W[k + 1][j]
            s += df * df
        end
        d2buf[k + 1] = s
        if s < bd
            bd = s
            bi = k
        end
    end
    return bi, bd
end

# ----------------------------------------------------------------- simple version
# plain loops; weights are a vector of nn vectors of nf doubles
function train_simple!(W::Vector{Vector{Float64}}, Z::Vector{Vector{Float64}},
                       order::Vector{Int}, steps::Int, nr::Int, nc::Int, nf::Int)
    nn = nr * nc
    d2buf = zeros(Float64, nn)
    for t in 0:steps-1
        x = Z[order[t + 1] + 1]
        b, _ = best_node!(W, x, d2buf, nf, nn)
        alpha = decay(t, ALPHA0, ALPHA1, steps)
        sigma = decay(t, SIGMA0, SIGMA1, steps)
        brow = div(b, nc)
        bcol = b % nc
        denom = 2 * sigma^2
        for k in 0:nn-1
            dr = (div(k, nc)) - brow
            dc = (k % nc) - bcol
            d2 = dr * dr + dc * dc
            h = alpha * exp(-d2 / denom)
            for j in 1:nf
                W[k + 1][j] = W[k + 1][j] + h * (x[j] - W[k + 1][j])
            end
        end
    end
    return W
end

# ----------------------------------------------------------------- fast version
# same arithmetic, but the weights live in an nf x nn matrix, buffers are
# preallocated, and the neighbourhood factor of every node is formed first
function train_fast!(W::Matrix{Float64}, Z::Vector{Vector{Float64}},
                     order::Vector{Int}, steps::Int, nr::Int, nc::Int, nf::Int)
    nn = nr * nc
    d2 = Vector{Float64}(undef, nn)
    h  = Vector{Float64}(undef, nn)
    rows = [div(k, nc) for k in 0:nn-1]
    cols = [k % nc  for k in 0:nn-1]
    for t in 0:steps-1
        x = Z[order[t + 1] + 1]
        @inbounds for k in 1:nn
            s = 0.0
            for j in 1:nf
                df = x[j] - W[j, k]
                s += df * df
            end
            d2[k] = s
        end
        bi = 1
        bd = d2[1]
        @inbounds for k in 2:nn
            if d2[k] < bd
                bd = d2[k]
                bi = k
            end
        end
        alpha = decay(t, ALPHA0, ALPHA1, steps)
        sigma = decay(t, SIGMA0, SIGMA1, steps)
        brow = rows[bi]
        bcol = cols[bi]
        denom = 2 * sigma^2
        @inbounds for k in 1:nn
            dr = rows[k] - brow
            dc = cols[k] - bcol
            d2[k] = dr * dr + dc * dc
            h[k]  = alpha * exp(-d2[k] / denom)
        end
        @inbounds for j in 1:nf
            xj = x[j]
            for k in 1:nn
                W[j, k] += h[k] * (xj - W[j, k])
            end
        end
    end
    return W
end

# ------------------------------------------------------- small pattern test
# A 3 x 4 map: check (a) that the arrays are laid out the way we assume
# (Wf[j, k] is node k, feature j), (b) that node k sits in row k div 4 and
# column k mod 4 -- compared against a plain nested-loop enumeration -- and
# (c) that the two training versions agree with a third, hand written loop.
function grid_check(nr::Int, nc::Int)
    nn = nr * nc
    ok = true
    k = 0
    for r in 0:nr-1
        for c in 0:nc-1
            ok &= (k == r * nc + c)          # node number counted row by row
            ok &= (div(k, nc) == r)
            ok &= (mod(k, nc) == c)
            k += 1
        end
    end
    ok &= (k == nn)
    return ok
end

function hand_train(W0::Vector{Vector{Float64}}, Z::Vector{Vector{Float64}},
                    order::Vector{Int}, steps::Int, nr::Int, nc::Int, nf::Int)
    nn = nr * nc
    W = [copy(W0[k]) for k in 1:nn]
    T = steps - 1
    for t in 0:steps-1
        x = Z[order[t + 1] + 1]
        bi = 0
        bd = Inf64
        for k in 1:nn
            s = 0.0
            for j in 1:nf
                df = x[j] - W[k][j]
                s += df * df
            end
            if s < bd
                bd = s
                bi = k
            end
        end
        b = bi - 1
        alpha = 0.5 * (0.01 / 0.5)^(t / T)
        sigma = 3.0 * (0.5 / 3.0)^(t / T)
        denom = 2 * sigma^2
        for r in 0:nr-1                       # nested loops over rows, columns
            for c in 0:nc-1
                k = r * nc + c
                dr = r - div(b, nc)
                dc = c - mod(b, nc)
                d2 = dr * dr + dc * dc
                h = alpha * exp(-d2 / denom)
                for j in 1:nf
                    W[k + 1][j] += h * (x[j] - W[k + 1][j])
                end
            end
        end
    end
    return W
end

function pattern_test()
    nr, nc, nn, nf = 3, 4, 12, 4
    Ws = [Vector{Float64}([k, -k, 0.5k, -0.5k]) for k in 0:nn-1]
    Wf = Matrix{Float64}(undef, nf, nn)
    for k in 0:nn-1, j in 1:nf
        Wf[j, k + 1] = Ws[k + 1][j]
    end
    layout = true
    for k in 0:nn-1, j in 1:nf
        layout &= (Wf[j, k + 1] == Ws[k + 1][j])
    end
    grid = grid_check(nr, nc) && grid_check(NROWS, NCOLS)
    # a pattern that only the correct (row, column) geometry can reproduce:
    # after one step with alpha = 0.5, sigma large, the winner moves towards x
    Z = [collect(0.1 * mod(7i + 3j, 11) - 0.5 for j in 1:nf) for i in 1:6]
    order = [mod(5t + 3, 6) for t in 1:20]
    Ws2 = [copy(Ws[k]) for k in 1:nn]
    Wf2 = copy(Wf)
    train_simple!(Ws2, Z, order, 20, nr, nc, nf)
    train_fast!(Wf2, Z, order, 20, nr, nc, nf)
    Wh = hand_train(Ws, Z, order, 20, nr, nc, nf)
    md = 0.0
    for k in 1:nn, j in 1:nf
        md = max(md, abs(Ws2[k][j] - Wf2[j, k]))
        md = max(md, abs(Ws2[k][j] - Wh[k][j]))
    end
    println("pattern test 3 x 4: layout=", layout, " grid=", grid,
            " simple_vs_fast max_diff=", md)
    return layout && grid && md == 0.0
end

# ----------------------------------------------------------------- measures
function best_nodes(Z::Vector{Vector{Float64}}, W::Matrix{Float64}, nf::Int, nn::Int)
    nodes = Vector{Int}(undef, length(Z))
    for i in 1:length(Z)
        x = Z[i]
        bi = 0
        bd = Inf64
        for k in 0:nn-1
            s = 0.0
            for j in 1:nf
                df = x[j] - W[j, k + 1]
                s += df * df
            end
            if s < bd
                bd = s
                bi = k
            end
        end
        nodes[i] = bi
    end
    return nodes
end

function quantization_error(Z::Vector{Vector{Float64}}, W::Matrix{Float64},
                            nodes::Vector{Int}, nf::Int)
    s = 0.0
    for i in 1:length(Z)
        x = Z[i]
        k = nodes[i]
        d = 0.0
        for j in 1:nf
            dd = x[j] - W[j, k + 1]
            d += dd * dd
        end
        s += sqrt(d)
    end
    return s / length(Z)
end

function is_neighbour(a::Int, b::Int, nc::Int)
    return abs((div(a, nc)) - (div(b, nc))) <= 1 && abs((a % nc) - (b % nc)) <= 1
end

function topological_error(Z::Vector{Vector{Float64}}, W::Matrix{Float64},
                           nodes::Vector{Int}, nf::Int, nn::Int, nc::Int)
    bad = 0
    for i in 1:length(Z)
        x = Z[i]
        key = [ (begin
                    s = 0.0
                    for j in 1:nf
                        d = x[j] - W[j, k]
                        s += d * d
                    end
                    s
                end, k) for k in 1:nn ]
        ord = sort(collect(1:nn); by = k -> (key[k][1], k))
        if !is_neighbour(nodes[i], ord[2] - 1, nc)
            bad += 1
        end
    end
    return bad / length(Z)
end

function nodes_used(nodes::Vector{Int}, nn::Int)
    used = falses(nn)
    for i in 1:length(nodes)
        used[nodes[i] + 1] = true
    end
    return count(used)
end

function purity(species::Vector{String}, nodes::Vector{Int}, nn::Int)
    members = [Int[] for _ in 1:nn]
    for i in 1:length(species)
        push!(members[nodes[i] + 1], i)
    end
    s = 0.0
    for i in 1:length(species)
        cnt = Dict{String,Int}()
        for p in members[nodes[i] + 1]
            cnt[species[p]] = get(cnt, species[p], 0) + 1
        end
        s += maximum(collect(values(cnt))) / length(members[nodes[i] + 1])
    end
    return s / length(species)
end

# ----------------------------------------------------------------- output
function write_weights(path::String, W::Matrix{Float64}, nc::Int)
    open(path, "w") do io
        println(io, "node,row,col,w1,w2,w3,w4")
        for k in 0:NNODES-1
            println(io, @sprintf("%d,%d,%d,%.15g,%.15g,%.15g,%.15g",
                                 k, div(k, nc), k % nc,
                                 W[1, k+1], W[2, k+1], W[3, k+1], W[4, k+1]))
        end
    end
end

function write_nodes(path::String, nodes::Vector{Int})
    open(path, "w") do io
        println(io, "flower,node")
        for i in 1:length(nodes)
            println(io, "$(i-1),$(nodes[i])")
        end
    end
end

function write_results(path::String, qe, te, nu, pu, md)
    open(path, "w") do io
        println(io, "{\"qe\": $(@sprintf("%.17g", qe)),")
        println(io, "\"te\": $(@sprintf("%.17g", te)),")
        println(io, "\"nodes_used\": $nu,")
        println(io, "\"purity\": $(@sprintf("%.17g", pu)),")
        println(io, "\"max_diff\": $(@sprintf("%.17g", md))}")
    end
end

# ----------------------------------------------------------------- main
function main()
    ok = pattern_test()

    X, species = read_iris("iris.csv")
    @assert length(X) == 150 "expected 150 flowers, got $(length(X))"
    st = read_indices("start.csv")
    od = read_indices("order.csv")
    @assert length(st) == NNODES "start.csv must list $(NNODES) flowers"
    @assert length(od) == NSTEPS "order.csv must list $(NSTEPS) flowers"
    for i in st, o in od
        @assert 0 <= i < 150 "row number out of range: $i"
    end

    Z = zscore(X, NFEAT)

    # initial weights: node k takes the z-scored start[k]
    Ws = [Vector{Float64}(undef, NFEAT) for _ in 1:NNODES]
    for k in 0:NNODES-1, j in 1:NFEAT
        Ws[k + 1][j] = Z[st[k + 1] + 1][j]
    end
    Wf = Matrix{Float64}(undef, NFEAT, NNODES)
    for k in 0:NNODES-1, j in 1:NFEAT
        Wf[j, k + 1] = Ws[k + 1][j]
    end

    train_simple!(Ws, Z, od, NSTEPS, NROWS, NCOLS, NFEAT)
    train_fast!(Wf, Z, od, NSTEPS, NROWS, NCOLS, NFEAT)

    max_diff = 0.0
    for k in 0:NNODES-1, j in 1:NFEAT
        max_diff = max(max_diff, abs(Ws[k + 1][j] - Wf[j, k + 1]))
    end

    nodes = best_nodes(Z, Wf, NFEAT, NNODES)
    qe = quantization_error(Z, Wf, nodes, NFEAT)
    te = topological_error(Z, Wf, nodes, NFEAT, NNODES, NCOLS)
    nu = nodes_used(nodes, NNODES)
    pu = purity(species, nodes, NNODES)

    write_weights("weights.csv", Wf, NCOLS)
    write_nodes("nodes.csv", nodes)
    write_results("results.json", qe, te, nu, pu, max_diff)

    println("pattern test ok = ", ok)
    @printf("qe = %.12g  te = %.12g  nodes_used = %d  purity = %.12g  max_diff = %.12g\n",
            qe, te, nu, pu, max_diff)
end

main()