# ---------------------------------------------------------------------------
# som_iris.jl -- Self-Organizing Map (Kohonen) on the iris dataset.
# No SOM packages: Julia stdlibs only (DelimitedFiles, Statistics, Printf,
# Random, LinearAlgebra).
#
#   julia som_iris.jl        (reads ./iris.csv, writes ./node_assignments.csv
#                             and ./som_weights.csv)
#
# SOM spec (as requested):
#   * grid 8 x 5 = 40 nodes; x-axis = column 1..8, y-axis = row 1..5
#   * weights initialised from 40 distinct random data rows
#   * 10,000 steps, ONE random sample (with replacement) per step
#   * Gaussian neighbourhood exp(-d2 / (2 sigma^2)) on grid positions
#   * exponential decay alpha 0.5 -> 0.01 and sigma 3.0 -> 0.5:
#       p_t = p_0 * (p_end / p_0)^((t-1)/(N-1))   (log-linear, exact endpoints)
#   * fixed seed (MersenneTwister(12345))
#   * every step's BMU + update implemented twice: "fast" (broadcasting)
#     and "simple" (plain loops); results compared step by step.
# ---------------------------------------------------------------------------
using DelimitedFiles
using Statistics
using Printf
using Random
using LinearAlgebra

# ------------------------------------------------------------------ data ----
function load_iris(path::String)
    data, hdr = readdlm(path, ','; header = true)
    n = size(data, 1)
    X = Matrix{Float64}(undef, n, 4)
    species = Vector{String}(undef, n)
    for i in 1:n
        for j in 1:4
            X[i, j] = Float64(data[i, j])
        end
        species[i] = String(data[i, 5])
    end
    return X, species, String.(hdr)
end

function zscore(X::Matrix{Float64})
    mu = vec(mean(X, dims = 1))
    sd = vec(std(X, dims = 1))          # sample std (n-1), Julia default
    return (X .- mu') ./ sd', mu, sd
end

# ------------------------------------------------------------------ grid ----
struct Grid
    nx::Int                 # columns (x-axis)
    ny::Int                 # rows    (y-axis)
    n::Int                  # total nodes = nx * ny
    col::Vector{Int}        # column of each node (1..nx)
    row::Vector{Int}        # row    of each node (1..ny)
    D2::Matrix{Float64}     # pairwise squared distances between node positions
end

function make_grid(nx::Int, ny::Int)
    n = nx * ny
    col = Vector{Int}(undef, n)
    row = Vector{Int}(undef, n)
    for k in 1:n
        col[k] = ((k - 1) % nx) + 1
        row[k] = div(k - 1, nx) + 1
    end
    D2 = zeros(Float64, n, n)
    for a in 1:n, b in 1:n
        D2[a, b] = Float64((col[a] - col[b])^2 + (row[a] - row[b])^2)
    end
    return Grid(nx, ny, n, col, row, D2)
end

function adjacent8(g::Grid, a::Int, b::Int)
    a == b && return false
    return abs(g.col[a] - g.col[b]) <= 1 && abs(g.row[a] - g.row[b]) <= 1
end

# ------------------------------------------------------------- SOM parts ----
function init_weights(X::Matrix{Float64}, g::Grid, rng::Random.AbstractRNG)
    n = size(X, 1)
    n >= g.n || error("need at least one data row per node")
    idx = randperm(rng, n)[1:g.n]      # g.n distinct random data rows
    return copy(X[idx, :])
end

# --- fast version (broadcasting / vectorised) ---
function bmu_fast(W::Matrix{Float64}, x::Vector{Float64})
    d2 = vec(sum(abs2, W .- x'; dims = 2))
    k = argmin(d2)
    return k, d2[k]
end

function update_fast!(W::Matrix{Float64}, x::Vector{Float64}, bmu::Int,
                      g::Grid, sigma::Float64, alpha::Float64)
    # note: D2[bmu, :] with a scalar index is a 1-d Vector, so reshape to n x 1
    h = reshape(exp.(-g.D2[bmu, :] ./ (2sigma^2)), :, 1)   # n x 1 neighbourhood
    # single fused broadcast: no intermediate n x p temporaries
    W .+= alpha .* h .* (x' .- W)              # (n x 1) .* (n x p) -> n x p
end

# --- simple version (plain loops, obviously correct) ---
function bmu_simple(W::Matrix{Float64}, x::Vector{Float64})
    m, p = size(W)
    bestk = 1
    bestd = Inf
    for k in 1:m
        s = 0.0
        for j in 1:p
            diff = W[k, j] - x[j]
            s += diff * diff
        end
        if s < bestd
            bestd = s
            bestk = k
        end
    end
    return bestk, bestd
end

function update_simple!(W::Matrix{Float64}, x::Vector{Float64}, bmu::Int,
                        g::Grid, sigma::Float64, alpha::Float64)
    m, p = size(W)
    c = 2sigma^2
    for k in 1:m
        h = exp(-g.D2[bmu, k] / c)
        for j in 1:p
            W[k, j] += alpha * h * (x[j] - W[k, j])
        end
    end
end

function decay_params(t::Int, nsteps::Int)
    f = (t - 1) / (nsteps - 1)
    alpha = 0.5 * (0.01 / 0.5)^f      # 0.5 -> 0.01, exponential
    sigma = 3.0 * (0.5 / 3.0)^f       # 3.0 -> 0.5, exponential
    return alpha, sigma
end

function train!(W::Matrix{Float64}, X::Matrix{Float64}, samples::Vector{Int},
                g::Grid, nsteps::Int, bmu_fn, upd_fn)
    for t in 1:nsteps
        alpha, sigma = decay_params(t, nsteps)
        x = X[samples[t], :]
        bmu, _ = bmu_fn(W, x)
        upd_fn(W, x, bmu, g, sigma, alpha)
    end
    return W
end

# ------------------------------------------- fast-vs-simple equivalence ----
function equivalence_check(X::Matrix{Float64}, samples::Vector{Int}, g::Grid,
                           W0::Matrix{Float64}, nsteps::Int)
    Wf = copy(W0)
    Ws = copy(W0)
    bmu_mismatch = 0
    max_d2 = 0.0
    max_W = 0.0
    for t in 1:nsteps
        alpha, sigma = decay_params(t, nsteps)
        x = X[samples[t], :]
        kf, df = bmu_fast(Wf, x)
        ks, ds = bmu_simple(Ws, x)
        kf == ks || (bmu_mismatch += 1)
        max_d2 = max(max_d2, abs(df - ds))
        update_fast!(Wf, x, kf, g, sigma, alpha)
        update_simple!(Ws, x, ks, g, sigma, alpha)
        max_W = max(max_W, maximum(abs, Wf .- Ws))
    end
    return bmu_mismatch, max_d2, max_W, Wf, Ws
end

# --------------------------------------------------------------- metrics ----
function assign_all(X::Matrix{Float64}, W::Matrix{Float64})
    n = size(X, 1)
    bmus = Vector{Int}(undef, n)
    dists = Vector{Float64}(undef, n)
    for i in 1:n
        k, d2 = bmu_fast(W, X[i, :])
        bmus[i] = k
        dists[i] = sqrt(d2)
    end
    return bmus, dists
end

function topographic_error(X::Matrix{Float64}, W::Matrix{Float64}, g::Grid)
    n = size(X, 1)
    nerr = 0
    for i in 1:n
        d2 = vec(sum(abs2, W .- X[i, :]'; dims = 2))
        p = sortperm(d2)
        b1, b2 = p[1], p[2]            # best and second-best BMU
        adjacent8(g, b1, b2) || (nerr += 1)
    end
    return nerr / n, nerr, n
end

function node_counts(bmus::Vector{Int}, g::Grid)
    counts = zeros(Int, g.n)
    for k in bmus
        counts[k] += 1
    end
    return counts
end

function purity(bmus::Vector{Int}, species::Vector{String}, g::Grid)
    n = length(bmus)
    correct = 0
    pure_used = 0
    used = 0
    for k in 1:g.n
        idx = findall(==(k), bmus)
        isempty(idx) && continue
        used += 1
        cnt = Dict{String, Int}()
        for i in idx
            cnt[species[i]] = get(cnt, species[i], 0) + 1
        end
        mx = maximum(values(cnt))
        correct += mx
        mx == length(idx) && (pure_used += 1)
    end
    return correct / n, pure_used, used
end

function umatrix(W::Matrix{Float64}, g::Grid)
    U = Vector{Float64}(undef, g.n)
    for a in 1:g.n
        s = 0.0
        c = 0
        for b in 1:g.n
            (a == b) && continue
            adjacent8(g, a, b) || continue
            s += norm(W[a, :] .- W[b, :])
            c += 1
        end
        U[a] = s / c
    end
    return U
end

# ---------------------------------------------------------------- output ----
function write_node_assignments(path::String, species::Vector{String},
                                bmus::Vector{Int}, dists::Vector{Float64}, g::Grid)
    open(path, "w") do io
        println(io, "sample_id,species,bmu_node,bmu_col,bmu_row,dist_to_bmu")
        for i in eachindex(species)
            k = bmus[i]
            @printf(io, "%d,%s,%d,%d,%d,%.6f\n", i, species[i], k, g.col[k], g.row[k], dists[i])
        end
    end
end

function write_weights(path::String, W::Matrix{Float64}, counts::Vector{Int}, g::Grid)
    open(path, "w") do io
        println(io, "node,col,row,w_sepal_length,w_sepal_width,w_petal_length,w_petal_width,n_samples")
        for k in 1:g.n
            @printf(io, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%d\n",
                    k, g.col[k], g.row[k], W[k, 1], W[k, 2], W[k, 3], W[k, 4], counts[k])
        end
    end
end

function print_umatrix(U::Vector{Float64}, g::Grid)
    @printf("U-matrix (mean 4-D distance to 8-neighbours): sum=%.6f min=%.4f max=%.4f\n",
            sum(U), minimum(U), maximum(U))
    for r in 1:g.ny
        vals = ((@sprintf("%.2f", U[(r - 1) * g.nx + c])) for c in 1:g.nx)
        println("  row ", r, ": ", join(vals, " "))
    end
end

function self_tests()
    # argmin on a vector returns the index of the (first) minimum
    @assert argmin([3.0, 1.0, 2.0]) == 2
    @assert argmin([1.0, 1.0, 2.0]) == 1
    g = make_grid(8, 5)
    nb1 = [b for b in 1:g.n if adjacent8(g, 1, b)]     # corner node: 3 neighbours
    @assert nb1 == [2, 9, 10]
    nb28 = [b for b in 1:g.n if adjacent8(g, 28, b)]   # interior node: 8 neighbours
    @assert length(nb28) == 8
    println("self-tests passed: argmin index semantics; corner/interior 8-neighbour counts")
end

# ----------------------------------------------------------------- main -----
function main()
    t_all = time()
    self_tests()

    # ---- 1. data ----
    X, species, hdr = load_iris("iris.csv")
    println("iris.csv columns: ", join(hdr, ", "))
    @printf("read %d samples x %d features\n", size(X, 1), size(X, 2))
    sp_counts = Dict{String, Int}()
    for s in species
        sp_counts[s] = get(sp_counts, s, 0) + 1
    end
    sorted_species = sort(collect(keys(sp_counts)))
    println("species counts: ", join((string(k, "=", sp_counts[k]) for k in sorted_species), ", "))
    Z, mu, sd = zscore(X)
    for j in 1:4
        @printf("  %-12s mean=%+8.4f sd=%7.4f  ->  z: mean=%+9.2e sd=%.6f\n",
                hdr[j], mu[j], sd[j], mean(Z[:, j]), std(Z[:, j]))
    end

    # ---- 2. SOM setup ----
    g = make_grid(8, 5)   # nx=8 columns (x-axis), ny=5 rows (y-axis) = 40 nodes
    println("grid 8 x 5: node k -> col=((k-1)%8)+1 (x), row=div(k-1,8)+1 (y); " *
            "x-axis = columns 1..8 (left to right), y-axis = rows 1..5 (bottom to top)")
    seed = 12345
    nsteps = 10_000
    rng = MersenneTwister(seed)
    samples = vec(rand(rng, 1:size(Z, 1), nsteps))   # one random sample per step
    W0 = init_weights(Z, g, rng)                     # weights from random data rows
    println("fixed seed = $seed; weights initialised from $(g.n) distinct random data rows")

    # ---- reference check FIRST: step-by-step equivalence over ALL steps.
    #      This also warms up / JIT-compiles both code paths, so the timings
    #      below measure execution only.
    nb, mdb, mdw, Wf_eq, Ws_eq = equivalence_check(Z, samples, g, W0, nsteps)
    @printf("step-by-step equivalence over all %d steps (same start, same sample order):\n", nsteps)
    @printf("  BMU mismatches            : %d\n", nb)
    @printf("  max |d2_fast - d2_simple| : %.3e\n", mdb)
    @printf("  max |W_fast - W_simple|   : %.3e\n", mdw)
    @assert nb == 0 "BMU mismatch between fast and simple implementations"
    @assert mdw < 1e-12 "weights diverged between fast and simple implementations"
    println("  PASS: fast (broadcasting) and simple (plain-loop) implementations agree")

    # ---- timed full training runs (fast and simple), after warm-up ----
    Wfast = copy(W0)
    t0 = time()
    train!(Wfast, Z, samples, g, nsteps, bmu_fast, update_fast!)
    t_fast = time() - t0

    Wsimple = copy(W0)
    t0 = time()
    train!(Wsimple, Z, samples, g, nsteps, bmu_simple, update_simple!)
    t_simple = time() - t0

    fdiff = maximum(abs, Wfast .- Wsimple)
    eqdiff = maximum(abs, Wf_eq .- Wfast)
    @printf("full %d-step runs agree: max |W_fast - W_simple| = %.3e (<= 1e-9: %s)\n",
            nsteps, fdiff, fdiff <= 1e-9)
    @printf("timed Wfast == equivalence-run Wf: max diff %.3e\n", eqdiff)
    @assert fdiff <= 1e-9
    @assert eqdiff <= 1e-12

    W = Wfast

    # ---- 5. metrics ----
    bmus, dists = assign_all(Z, W)
    qe = mean(dists)
    qemax = maximum(dists)
    terr, nerr, n = topographic_error(Z, W, g)
    counts = node_counts(bmus, g)
    used = count(>(0), counts)
    pur, pure_used, _ = purity(bmus, species, g)
    U = umatrix(W, g)

    println()
    @printf("quantisation error : mean %.4f  (max %.4f)   [Euclidean, z-scored 4-D]\n", qe, qemax)
    @printf("topographic error  : %.4f   (%d/%d samples: best & 2nd-best BMU not 8-adjacent)\n", terr, nerr, n)
    @printf("nodes used         : %d / %d\n", used, g.n)
    @printf("purity             : %.4f   (sample-weighted majority species; %d/%d used nodes pure)\n",
            pur, pure_used, used)
    @printf("run time           : training fast %.3f s | simple %.3f s | total script %.3f s\n",
            t_fast, t_simple, time() - t_all)

    # ---- 6. outputs ----
    write_node_assignments("node_assignments.csv", species, bmus, dists, g)
    write_weights("som_weights.csv", W, counts, g)
    println("wrote node_assignments.csv  columns: sample_id,species,bmu_node,bmu_col,bmu_row,dist_to_bmu")
    println("wrote som_weights.csv       columns: node,col,row,w_sepal_length,w_sepal_width,w_petal_length,w_petal_width,n_samples")
    print_umatrix(U, g)
end

main()
