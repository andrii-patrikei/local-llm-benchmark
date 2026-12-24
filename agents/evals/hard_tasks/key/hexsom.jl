# A batch map on a hexagonal grid without edges (a torus), then groups of nodes that touch each other (Ward).
const ROWS, COLS, ROUNDS, GROUPS = 10, 12, 60, 6
const NODES = ROWS * COLS

function distances(X, W)                                      # from every node (row) to every measurement (column)
    E = zeros(NODES, size(X, 2))
    for i in axes(X, 2), k in 1:NODES
        s = 0.0
        for d in axes(X, 1)
            s += (X[d, i] - W[d, k])^2
        end
        E[k, i] = sqrt(s)
    end
    E
end

function main()
    X = reduce(hcat, [parse.(Float64, split(l, ',')) for l in readlines("states.csv")[2:end]])      # one column for every measurement
    n = size(X, 2)
    mean = sum(X, dims=2) / n
    X = (X .- mean) ./ sqrt.(sum((X .- mean) .^ 2, dims=2) / n)
    W = X[:, parse.(Int, readlines("start_nodes.csv")[2:end]).+1]

    row, col = [k ÷ COLS for k in 0:NODES-1], [k % COLS for k in 0:NODES-1]
    height = sqrt(3) / 2
    px, py = col .+ 0.5 .* (row .% 2), row .* height
    far = [minimum(hypot(px[a] - px[b] + p * COLS, py[a] - py[b] + q * ROWS * height) for p in -1:1, q in -1:1) for a in 1:NODES, b in 1:NODES]
    near = [findall(d -> abs(d - 1) < 1e-6, far[:, k]) for k in 1:NODES]

    for t in 0:ROUNDS-1
        sigma = 4 * (0.5 / 4)^(t / (ROUNDS - 1))
        best = vec(getindex.(argmin(distances(X, W), dims=1), 1))
        h = exp.(-far[:, best] .^ 2 ./ (2 * sigma^2))
        W = (X * h') ./ sum(h, dims=2)'
    end
    E = distances(X, W)
    order = [partialsortperm(view(E, :, i), 1:2) for i in 1:n]
    best, second = first.(order), last.(order)

    group, middle, size_, cost = collect(1:NODES), copy(W), ones(NODES), 0.0       # a group has the number of its smallest node
    for _ in 1:NODES-GROUPS
        cost, a, b = minimum((size_[p] * size_[q] / (size_[p] + size_[q]) * sum(abs2, middle[:, p] - middle[:, q]), p, q)
                             for (p, q) in unique((group[k], group[m]) for k in 1:NODES for m in near[k] if group[k] < group[m]))
        middle[:, a] = (size_[a] * middle[:, a] + size_[b] * middle[:, b]) / (size_[a] + size_[b])
        size_[a] += size_[b]
        replace!(group, b => a)
    end
    names = sort(unique(group))
    open("nodes.csv", "w") do f
        println(f, "node,w1,w2,w3,w4,w5,u,group")
        for k in 1:NODES
            u = sum(sqrt(sum(abs2, W[:, k] - W[:, m])) for m in near[k]) / length(near[k])
            println(f, join((k - 1, W[:, k]..., u, findfirst(==(group[k]), names) - 1), ","))
        end
    end
    open("rows.csv", "w") do f
        println(f, "row,node")
        foreach(i -> println(f, i - 1, ",", best[i] - 1), 1:n)
    end
    te = count(second[i] ∉ near[best[i]] for i in 1:n) / n
    open(f -> println(f, "{\"qe\": ", sum(minimum(E, dims=1)) / n, ", \"te\": ", te, ", \"nodes_used\": ", length(unique(best)), ", \"last_cost\": ", cost, "}"), "results.json", "w")
end

main()
