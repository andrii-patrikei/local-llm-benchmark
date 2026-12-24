# A self-organizing map of movements. The distance is dynamic time warping, and a node learns along the warping path.
const ROWS, COLS, LENGTH = 4, 5, 48
const NODES = ROWS * COLS

function sums!(S, w, x)                                       # S has one more row and column in front, filled with Inf
    n = size(x, 2)
    fill!(S, Inf)
    S[1, 1] = 0
    @inbounds for j in 0:n-1, i in 0:LENGTH-1
        5 * abs(i * (n - 1) - j * (LENGTH - 1)) > (LENGTH - 1) * (n - 1) && continue
        cost = (w[1, i+1] - x[1, j+1])^2 + (w[2, i+1] - x[2, j+1])^2
        S[i+2, j+2] = cost + min(S[i+1, j+1], S[i+1, j+2], S[i+2, j+1])
    end
    sqrt(S[LENGTH+1, n+1])
end

function learn!(w, S, x, rate)                                # every point of the node goes towards the mean of the points that the path joins it with
    total, many = zeros(2, LENGTH), zeros(Int, LENGTH)
    i, j = LENGTH, size(x, 2)
    while true
        total[1, i] += x[1, j]
        total[2, i] += x[2, j]
        many[i] += 1
        i == j == 1 && break
        both, up, left = S[i, j], S[i, j+1], S[i+1, j]        # the sums of (i - 1, j - 1), (i - 1, j) and (i, j - 1)
        if both <= up && both <= left
            i -= 1
            j -= 1
        elseif up <= left
            i -= 1
        else
            j -= 1
        end
    end
    for i in 1:LENGTH, c in 1:2
        w[c, i] += rate * (total[c, i] / many[i] - w[c, i])
    end
end

function main()
    rows = split.(readlines("recordings.csv")[2:end], ',')
    number = [parse(Int, r[1]) for r in rows]
    x = [reduce(hcat, [[parse(Float64, r[4]), parse(Float64, r[5])] for r in rows[number.==k]]) for k in 0:maximum(number)]
    kind = [rows[findfirst(==(k), number)][2] for k in 0:maximum(number)]
    start, order = [parse.(Int, readlines(f)[2:end]) for f in ("start.csv", "order.csv")]
    w = map(start) do r
        s = x[r+1]
        n = size(s, 2)
        reduce(hcat, map(0:LENGTH-1) do i
            low, rest = divrem(i * (n - 1), LENGTH - 1)
            s[:, low+1] .+ rest / (LENGTH - 1) .* (s[:, min(low + 2, n)] .- s[:, low+1])
        end)
    end
    tables = [[zeros(LENGTH + 1, size(c, 2) + 1) for _ in 1:NODES] for c in x]
    function distances(r)
        d = zeros(NODES)
        for k in 1:NODES
            d[k] = sums!(tables[r][k], w[k], x[r])
        end
        d
    end
    for (t, number) in enumerate(order)
        r = number + 1
        best = argmin(distances(r)) - 1
        part = (t - 1) / (length(order) - 1)
        alpha, sigma = 0.5 * (0.02 / 0.5)^part, 2.5 * (0.4 / 2.5)^part
        for k in 0:NODES-1
            far = (k ÷ COLS - best ÷ COLS)^2 + (k % COLS - best % COLS)^2
            learn!(w[k+1], tables[r][k+1], x[r], alpha * exp(-far / (2 * sigma^2)))
        end
    end
    open("weights.csv", "w") do f
        println(f, "node,step,a,b")
        for k in 1:NODES, i in 1:LENGTH
            println(f, k - 1, ",", i - 1, ",", w[k][1, i], ",", w[k][2, i])
        end
    end
    D = [distances(r) for r in eachindex(x)]
    best = [argmin(d) - 1 for d in D]
    second = [partialsortperm(d, 2) - 1 for d in D]
    open("nodes.csv", "w") do f
        println(f, "recording,node,distance")
        foreach(r -> println(f, r - 1, ",", best[r], ",", minimum(D[r])), eachindex(x))
    end
    apart = count(abs(a ÷ COLS - b ÷ COLS) + abs(a % COLS - b % COLS) != 1 for (a, b) in zip(best, second))
    most = sum(maximum(count(==(name), kind[best.==b]) for name in unique(kind)) for b in unique(best))
    n = length(x)
    open(f -> println(f, "{\"qe\": ", sum(minimum, D) / n, ", \"te\": ", apart / n, ", \"nodes_used\": ", length(unique(best)), ", \"purity\": ", most / n, "}"), "results.json", "w")
end

main()
