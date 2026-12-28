using Printf

function next_u!(x::Ref{Int64})
    x[] = (1103515245 * x[] + 12345) % Int64(2147483648)
    return x[] / 2147483648.0
end

function run_one_seed(seed::Int, list_idx::Vector{Int}, data::Matrix{Float64}, lows::Vector{Float64}, highs::Vector{Float64}, species::Vector{String})
    state = Ref{Int64}(Int64(seed))
    # weights 40 x 4
    W = Matrix{Float64}(undef, 40, 4)
    for i in 1:40
        for j in 1:4
            u = next_u!(state)
            W[i, j] = lows[j] + u * (highs[j] - lows[j])
        end
    end
    L = length(list_idx)
    for t in 0:9999
        u = next_u!(state)
        pos = floor(Int, u * L) + 1  # 1-based index into list_idx
        fi = list_idx[pos]  # 1-based flower index
        # winner
        best_node = 1
        best_dist2 = Inf
        for n in 1:40
            d2 = 0.0
            for j in 1:4
                diff = data[fi, j] - W[n, j]
                d2 += diff * diff
            end
            if d2 < best_dist2
                best_dist2 = d2
                best_node = n
            end
        end
        a = 0.5 - 0.49 * t / 9999
        s = 3.0 - 2.5 * t / 9999
        wr = div(best_node - 1, 5)
        wc = rem(best_node - 1, 5)
        for n in 1:40
            r = div(n - 1, 5)
            c = rem(n - 1, 5)
            dgrid = sqrt((r - wr)^2 + (c - wc)^2)
            h = exp(-dgrid^2 / (2 * s^2))
            coeff = a * h
            for j in 1:4
                W[n, j] += coeff * (data[fi, j] - W[n, j])
            end
        end
    end
    # assignment
    counts = zeros(Int, 40, 3) # species order: setosa, versicolor, virginica (map by index)
    # Need species index mapping
    qe_sum = 0.0
    for fi in 1:150
        best_node = 1
        best_dist = Inf
        for n in 1:40
            d2 = 0.0
            for j in 1:4
                diff = data[fi, j] - W[n, j]
                d2 += diff * diff
            end
            if d2 < best_dist
                best_dist = d2
                best_node = n
            end
        end
        qe_sum += sqrt(best_dist)
        si = species[fi] == "setosa" ? 1 : (species[fi] == "versicolor" ? 2 : 3)
        counts[best_node, si] += 1
    end
    setosa_nodes = 0
    others_nodes = 0
    for n in 1:40
        c1, c2, c3 = counts[n, 1], counts[n, 2], counts[n, 3]
        if c1 > c2 && c1 > c3
            setosa_nodes += 1
        elseif c2 > c1 && c2 > c3
            others_nodes += 1
        elseif c3 > c1 && c3 > c2
            others_nodes += 1
        end
    end
    return setosa_nodes, others_nodes, qe_sum / 150.0
end

function main()
    lines = readlines("iris.csv")
    data_raw = Matrix{Float64}(undef, 150, 4)
    species = Vector{String}(undef, 150)
    for idx in 1:150
        parts = split(lines[idx + 1], ',')
        for j in 1:4
            data_raw[idx, j] = parse(Float64, parts[j])
        end
        species[idx] = strip(parts[5], '"')
    end
    data = Matrix{Float64}(undef, 150, 4)
    lows = Vector{Float64}(undef, 4)
    highs = Vector{Float64}(undef, 4)
    for j in 1:4
        mean = sum(data_raw[:, j]) / 150.0
        var = sum((data_raw[:, j] .- mean).^2) / (150 - 1)
        sd = sqrt(var)
        for i in 1:150
            data[i, j] = (data_raw[i, j] - mean) / sd
        end
        lows[j] = minimum(data[:, j])
        highs[j] = maximum(data[:, j])
    end
    listA = collect(1:150)
    setosa_idx = [i for i in 1:150 if species[i] == "setosa"]
    @assert length(setosa_idx) == 50
    listB = vcat(listA, setosa_idx, setosa_idx, setosa_idx)

    setosa_a_total = 0
    setosa_b_total = 0
    others_a_total = 0
    others_b_total = 0
    qe_a_sum = 0.0
    qe_b_sum = 0.0
    maps_with_more = 0
    for seed in 1:20
        sa, oa, qea = run_one_seed(seed, listA, data, lows, highs, species)
        sb, ob, qeb = run_one_seed(seed, listB, data, lows, highs, species)
        setosa_a_total += sa
        setosa_b_total += sb
        others_a_total += oa
        others_b_total += ob
        qe_a_sum += qea
        qe_b_sum += qeb
        if sb > sa
            maps_with_more += 1
        end
        println("seed $seed: A setosa=$sa others=$oa qe=$(qea); B setosa=$sb others=$ob qe=$(qeb)")
    end
    qe_a = qe_a_sum / 20.0
    qe_b = qe_b_sum / 20.0
    # Write JSON with full precision
    open("results.json", "w") do io
        write(io, "{\n")
        write(io, "  \"setosa_nodes_a\": $setosa_a_total,\n")
        write(io, "  \"setosa_nodes_b\": $setosa_b_total,\n")
        write(io, "  \"others_nodes_a\": $others_a_total,\n")
        write(io, "  \"others_nodes_b\": $others_b_total,\n")
        write(io, "  \"quantization_error_a\": $(repr(qe_a)),\n")
        write(io, "  \"quantization_error_b\": $(repr(qe_b)),\n")
        write(io, "  \"maps_with_more\": $maps_with_more\n")
        write(io, "}\n")
    end
    println("setosa_nodes_a=$setosa_a_total setosa_nodes_b=$setosa_b_total others_nodes_a=$others_a_total others_nodes_b=$others_b_total qe_a=$qe_a qe_b=$qe_b maps_with_more=$maps_with_more")
end

main()
