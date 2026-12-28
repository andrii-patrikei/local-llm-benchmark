function parse_csv(path::String)
    txt = read(path, String)
    rows = Vector{Vector{String}}()
    row = Vector{String}()
    field = IOBuffer()
    in_quotes = false
    i = 1
    n = length(txt)
    # Iterate over characters (ASCII expected, but handle general)
    chars = collect(txt)
    n = length(chars)
    while i <= n
        c = chars[i]
        if in_quotes
            if c == '"'
                if i < n && chars[i+1] == '"'
                    print(field, '"')
                    i += 2
                else
                    in_quotes = false
                    i += 1
                end
            else
                print(field, c)
                i += 1
            end
        else
            if c == '"'
                in_quotes = true
                i += 1
            elseif c == ','
                push!(row, String(take!(field)))
                i += 1
            elseif c == '\r'
                # handle CRLF or CR
                push!(row, String(take!(field)))
                push!(rows, row)
                row = Vector{String}()
                if i < n && chars[i+1] == '\n'
                    i += 2
                else
                    i += 1
                end
            elseif c == '\n'
                push!(row, String(take!(field)))
                push!(rows, row)
                row = Vector{String}()
                i += 1
            else
                print(field, c)
                i += 1
            end
        end
    end
    # trailing field/row if file does not end with newline
    last_field = String(take!(field))
    if !isempty(row) || !isempty(last_field)
        push!(row, last_field)
        push!(rows, row)
    end
    return rows
end

function mean_std_sample(vals::Vector{Float64})
    n = length(vals)
    m = sum(vals) / n
    if n <= 1
        return m, 0.0
    end
    var = sum((v - m)^2 for v in vals) / (n - 1)
    return m, sqrt(var)
end

function main()
    rows = parse_csv("movement.csv")
    header = rows[1]
    @assert length(header) == 29 "header has $(length(header)) columns"
    data = Vector{NamedTuple{(:child, :task, :x), Tuple{String, Int, Vector{Float64}}} }()
    for r in rows[2:end]
        @assert length(r) == 29 "row has $(length(r)) columns: $r"
        child = r[1]
        task = parse(Int, strip(r[2]))
        x = [parse(Float64, strip(v)) for v in r[3:end]]
        @assert length(x) == 27
        push!(data, (child=child, task=task, x=x))
    end
    @assert length(data) == 432

    children_sorted = sort(unique([d.child for d in data]))
    @assert length(children_sorted) == 54
    child_index = Dict(c => i for (i, c) in enumerate(children_sorted)) # 1-based in Julia; number = i-1
    # fold of child = (index-1) mod 9
    fold_of = Dict(c => (child_index[c] - 1) % 9 for c in children_sorted)

    # Precompute own scaling per child
    own_scaled = Dict{String, Vector{Vector{Float64}}}() # child -> scaled rows in data order? We'll map by data index instead
    # Compute per child mean/std per feature over its 8 recordings
    own_params = Dict{String, Vector{Tuple{Float64, Float64}}}()
    for c in children_sorted
        recs = [d.x for d in data if d.child == c]
        @assert length(recs) == 8
        params = Vector{Tuple{Float64, Float64}}()
        for f in 1:27
            m, s = mean_std_sample([recs[k][f] for k in 1:8])
            push!(params, (m, s))
        end
        own_params[c] = params
    end
    # Scaled own version of each record (same order as data)
    data_own = Vector{Vector{Float64}}(undef, length(data))
    for idx in 1:length(data)
        d = data[idx]
        params = own_params[d.child]
        data_own[idx] = [params[f][2] == 0.0 ? 0.0 : (d.x[f] - params[f][1]) / params[f][2] for f in 1:27]
    end

    right_common = 0
    right_own = 0
    per_child_common = Dict{String, Int}(c => 0 for c in children_sorted)
    per_child_own = Dict{String, Int}(c => 0 for c in children_sorted)
    confusion_common = Dict{Tuple{Int, Int}, Int}()

    function predict(centroids::Vector{Vector{Float64}}, x::Vector{Float64})
        best_task = 1
        best_dist = Inf
        for t in 1:7
            c = centroids[t]
            dist = 0.0
            for f in 1:27
                diff = x[f] - c[f]
                dist += diff * diff
            end
            if dist < best_dist  # strict: ties keep smaller task
                best_dist = dist
                best_task = t
            end
        end
        return best_task
    end

    function centroids_from(train_idx::Vector{Int}, scaled::Vector{Vector{Float64}}, tasks::Vector{Int})
        cents = Vector{Vector{Float64}}()
        for t in 1:7
            rows_t = [scaled[i] for i in train_idx if tasks[i] == t]
            @assert !isempty(rows_t)
            push!(cents, [sum(rows_t[k][f] for k in 1:length(rows_t)) / length(rows_t) for f in 1:27])
        end
        return cents
    end

    tasks = [d.task for d in data]
    children = [d.child for d in data]

    for fold in 0:8
        train_idx = Int[]
        test_idx = Int[]
        for idx in 1:length(data)
            if fold_of[children[idx]] == fold
                push!(test_idx, idx)
            else
                push!(train_idx, idx)
            end
        end
        # Common scaling
        train_scaled_common = Vector{Vector{Float64}}(undef, length(data))
        # compute params
        common_params = Vector{Tuple{Float64, Float64}}()
        for f in 1:27
            m, s = mean_std_sample([data[i].x[f] for i in train_idx])
            push!(common_params, (m, s))
        end
        for idx in 1:length(data)
            # only need train and test, but compute all
            train_scaled_common[idx] = [(common_params[f][2] == 0.0 ? 0.0 : (data[idx].x[f] - common_params[f][1]) / common_params[f][2]) for f in 1:27]
        end
        cents_common = centroids_from(train_idx, train_scaled_common, tasks)
        for idx in test_idx
            pred = predict(cents_common, train_scaled_common[idx])
            if pred == tasks[idx]
                right_common += 1
                per_child_common[children[idx]] += 1
            else
                key = (min(tasks[idx], pred), max(tasks[idx], pred))
                confusion_common[key] = get(confusion_common, key, 0) + 1
            end
        end

        # Own scaling
        cents_own = centroids_from(train_idx, data_own, tasks)
        for idx in test_idx
            pred = predict(cents_own, data_own[idx])
            if pred == tasks[idx]
                right_own += 1
                per_child_own[children[idx]] += 1
            end
        end
    end

    children_better = count(c -> per_child_own[c] > per_child_common[c], children_sorted)
    children_worse = count(c -> per_child_own[c] < per_child_common[c], children_sorted)

    # mixed_up: max count, tie smaller first then smaller second
    best_pair = nothing
    best_count = -1
    for (pair, cnt) in confusion_common
        if cnt > best_count || (cnt == best_count && (pair[1] < best_pair[1] || (pair[1] == best_pair[1] && pair[2] < best_pair[2])))
            best_count = cnt
            best_pair = pair
        end
    end
    @assert best_pair !== nothing

    json = """
    {"right_common": $right_common, "right_own": $right_own, "children_better": $children_better, "children_worse": $children_worse, "mixed_up": [$(best_pair[1]), $(best_pair[2]), $best_count]}
    """
    write("results.json", json)
    println(json)
end

main()
