using Printf

function read_iris()
    rows = [split(replace(line, "\"" => ""), ",") for line in readlines("iris.csv")[2:end]]
    X = [parse(Float64, r[j]) for r in rows, j in 1:4]
    for j in 1:4
        X[:, j] .-= sum(X[:, j]) / size(X, 1)
        X[:, j] ./= sqrt(sum(abs2, X[:, j]) / size(X, 1))     # divides by n
    end
    X, [String(r[5]) for r in rows]
end

numbers(name) = parse.(Int, readlines(name)[2:end])

grid2(k, b) = (fld(k - 1, 5) - fld(b - 1, 5))^2 + (mod(k - 1, 5) - mod(b - 1, 5))^2

function best(W, X, i)
    b, least = 1, Inf
    for k in 1:40
        d = 0.0
        for j in 1:4
            d += (X[i, j] - W[k, j])^2
        end
        if d < least
            b, least = k, d
        end
    end
    b
end

function train(X, start, order, with_table)
    W, T, h = X[start, :], length(order), zeros(66)
    for t in 0:T-1
        i = order[t+1]
        a, s = 0.5 * (0.01 / 0.5)^(t / (T - 1)), 3 * (0.5 / 3)^(t / (T - 1))
        b = best(W, X, i)
        if with_table                                         # the same number for all nodes at the same distance
            for d in 0:65
                h[d+1] = a * exp(-d / (2 * s^2))
            end
        end
        for k in 1:40
            g = with_table ? h[grid2(k, b)+1] : a * exp(-grid2(k, b) / (2 * s^2))
            for j in 1:4
                W[k, j] += g * (X[i, j] - W[k, j])
            end
        end
    end
    W
end

function main()
    X, species = read_iris()
    start, order = numbers("start.csv") .+ 1, numbers("order.csv") .+ 1
    W = train(X, start, order, true)
    diff = maximum(abs.(W .- train(X, start, order, false)))
    D = [sqrt(sum(abs2, X[i, :] .- W[k, :])) for i in axes(X, 1), k in 1:40]
    two = [sortperm(D[i, :])[1:2] for i in axes(X, 1)]
    b = first.(two)
    te = count(p -> abs(fld(p[1] - 1, 5) - fld(p[2] - 1, 5)) > 1 || abs(mod(p[1] - 1, 5) - mod(p[2] - 1, 5)) > 1, two) / 150
    used = unique(b)
    purity = sum(maximum(count(==(s), species[b.==k]) for s in unique(species)) for k in used) / 150
    open("weights.csv", "w") do f
        println(f, "node,row,col,w1,w2,w3,w4")
        for k in 1:40
            @printf(f, "%d,%d,%d,%.15g,%.15g,%.15g,%.15g\n", k - 1, fld(k - 1, 5), mod(k - 1, 5), W[k, 1], W[k, 2], W[k, 3], W[k, 4])
        end
    end
    open("nodes.csv", "w") do f
        println(f, "flower,node")
        foreach(i -> println(f, i - 1, ",", b[i] - 1), 1:150)
    end
    open("results.json", "w") do f
        @printf(f, "{\"qe\": %.12g, \"te\": %.12g, \"nodes_used\": %d, \"purity\": %.12g, \"max_diff\": %.3g}\n",
            sum(D[i, b[i]] for i in 1:150) / 150, te, length(used), purity, diff)
    end
end

main()
