
# CSV parser RFC4180
function parse_csv(path)
    text = read(path, String)
    rows = []
    i = 1
    n = length(text)
    while i <= n
        # skip empty trailing? handle lines
        row = String[]
        # parse one record
        while true
            field = IOBuffer()
            if i <= n && text[i] == '"'
                i += 1
                while i <= n
                    c = text[i]
                    if c == '"'
                        if i < n && text[i+1] == '"'
                            print(field, '"')
                            i += 2
                        else
                            i += 1
                            break
                        end
                    else
                        print(field, c)
                        i += 1
                    end
                end
            else
                while i <= n && text[i] != ',' && text[i] != '\n' && text[i] != '\r'
                    print(field, text[i])
                    i += 1
                end
            end
            push!(row, String(take!(field)))
            if i <= n && text[i] == ','
                i += 1
                continue
            elseif i <= n && text[i] == '\r'
                i += 1
                if i <= n && text[i] == '\n'; i += 1; end
                break
            elseif i <= n && text[i] == '\n'
                i += 1
                break
            else
                break
            end
        end
        # skip empty row if at EOF
        if length(row)==1 && row[1]=="" && i>n
            break
        end
        push!(rows, row)
    end
    return rows
end

function dist(a, b)
    s = 0.0
    for k in 1:length(a)
        d = a[k]-b[k]
        s += d*d
    end
    return sqrt(s)
end

function winner_and_second(nodes, x)
    ds = [(dist(nodes[idx,:], x), idx) for idx in 1:25]
    sort!(ds)
    return ds[1][2]-1, ds[2][2]-1, ds[1][1], ds[2][1]
end

function winner(nodes, x)
    best = 1; bestd = Inf
    for idx in 1:25
        d = dist(nodes[idx,:], x)
        if d < bestd
            best = idx; bestd = d
        end
    end
    return best-1, bestd
end

function train_som(X) # X: n x D, file order
    n = size(X,1); D = size(X,2)
    nodes = zeros(25, D)
    for i in 0:24
        idx = floor(Int, i * n / 25) + 1 # 1-based
        nodes[i+1,:] = X[idx,:]
    end
    # grid coords
    r = [div(i,5) for i in 0:24]
    c = [rem(i,5) for i in 0:24]
    for t in 0:49
        s = 2.5 - 2*t/49
        wins = Int[]
        sizehint!(wins, n)
        for j in 1:n
            w, _ = winner(nodes, X[j,:])
            push!(wins, w)
        end
        newnodes = zeros(25, D)
        for i in 0:24
            wsum = 0.0
            acc = zeros(D)
            for j in 1:n
                wnode = wins[j]
                dr = r[i+1]-r[wnode+1]
                dc = c[i+1]-c[wnode+1]
                d2 = dr*dr + dc*dc
                wt = exp(-d2/(2*s*s))
                wsum += wt
                acc .+= wt .* X[j,:]
            end
            newnodes[i+1,:] = acc ./ wsum
        end
        nodes = newnodes
    end
    return nodes
end

function main()
    rows = parse_csv("movement.csv")
    header = rows[1]
    data_rows = rows[2:end]
    nrec = length(data_rows)
    @assert nrec == 432
    children = [r[1] for r in data_rows]
    tasks = [parse(Int, r[2]) for r in data_rows]
    D = length(header)-2
    Xraw = zeros(nrec, D)
    for j in 1:nrec
        for k in 1:D
            Xraw[j,k] = parse(Float64, data_rows[j][2+k])
        end
    end
    # scaling per child
    uniq = unique(children) # preserve? use grouping
    X = zeros(nrec, D)
    # group indices by child
    groups = Dict{String, Vector{Int}}()
    for j in 1:nrec
        push!(get!(groups, children[j], Int[]), j)
    end
    for (child, idxs) in groups
        @assert length(idxs)==8
        for k in 1:D
            vals = [Xraw[j,k] for j in idxs]
            m = sum(vals)/length(vals)
            # sample std n-1
            ss = sum((v-m)^2 for v in vals)/(length(vals)-1)
            sd = sqrt(ss)
            for j in idxs
                X[j,k] = sd == 0.0 ? 0.0 : (Xraw[j,k]-m)/sd
            end
        end
    end

    # Part 1
    nodes1 = train_som(X)
    wins1 = Int[]
    dists1 = Float64[]
    seconds1 = Int[]
    for j in 1:nrec
        w, sd_ = winner(nodes1, X[j,:])
        _, w2, _, _ = winner_and_second(nodes1, X[j,:])
        push!(wins1, w); push!(dists1, sd_); push!(seconds1, w2)
    end
    qe = sum(dists1)/nrec
    # neighbour check
    function is_neigh(a,b)
        return abs(div(a,5)-div(b,5)) <= 1 && abs(rem(a,5)-rem(b,5)) <= 1 && a != b
    end
    te_count = 0
    for j in 1:nrec
        if !is_neigh(wins1[j], seconds1[j])
            te_count += 1
        end
    end
    te = te_count / nrec
    empty_nodes = 25 - length(Set(wins1))

    # Part 2 folds
    # sort child names by Unicode code point: UTF-8 byte order equals code point order
    sorted_children = sort(unique(children), by = x -> codeunits(x))
    # Julia sort by codeunits vector? codeunits returns Vector{UInt8} lexicographic ok
    child_fold = Dict{String, Int}()
    for (i, ch) in enumerate(sorted_children)
        child_fold[ch] = (i-1) % 9
    end

    right_by_node = 0
    right_by_group = 0
    fold0_qe = 0.0

    for fold in 0:8
        train_idx = [j for j in 1:nrec if child_fold[children[j]] != fold]
        test_idx = [j for j in 1:nrec if child_fold[children[j]] == fold]
        Xtrain = X[train_idx, :]
        nodes = train_som(Xtrain)
        # training winners
        train_wins = Int[]
        train_dists = Float64[]
        for j in train_idx
            w, d = winner(nodes, X[j,:])
            push!(train_wins, w); push!(train_dists, d)
        end
        if fold == 0
            fold0_qe = sum(train_dists)/length(train_dists)
        end
        # node -> task majority
        node_task = fill(-1, 25)
        for node in 0:24
            counts = zeros(Int, 8) # tasks 1..7, index task
            for (idx_pos, w) in enumerate(train_wins)
                if w == node
                    counts[tasks[train_idx[idx_pos]]] += 1
                end
            end
            if sum(counts) > 0
                best_task = 1; best_c = -1
                for tsk in 1:7
                    if counts[tsk] > best_c
                        best_c = counts[tsk]; best_task = tsk
                    end
                end
                node_task[node+1] = best_task
            end
        end
        # test by node
        test_wins = Int[]
        for j in test_idx
            w, _ = winner(nodes, X[j,:])
            push!(test_wins, w)
            if node_task[w+1] != -1 && node_task[w+1] == tasks[j]
                right_by_node += 1
            end
        end

        # hierarchical grouping
        # groups: vector of vectors of node numbers (0-based)
        groups_g = [[i] for i in 0:24]
        # precompute pairwise node distances
        pd = zeros(25,25)
        for a in 0:24
            for b in 0:24
                pd[a+1,b+1] = dist(nodes[a+1,:], nodes[b+1,:])
            end
        end
        function avg_dist(g1, g2)
            s = 0.0; cnt = 0
            for a in g1
                for b in g2
                    s += pd[a+1,b+1]; cnt += 1
                end
            end
            return s/cnt
        end
        for _ in 1:18
            best_pair = nothing; best_val = Inf; best_key = nothing
            for gi in 1:length(groups_g)
                for gj in gi+1:length(groups_g)
                    v = avg_dist(groups_g[gi], groups_g[gj])
                    # key: smallest node of first group (by min), then smallest of other
                    # Ensure ordering: group with smaller min first
                    a_min = minimum(groups_g[gi]); b_min = minimum(groups_g[gj])
                    if a_min < b_min
                        key = (a_min, b_min)
                    else
                        key = (b_min, a_min)
                    end
                    if v < best_val || (v == best_val && key < best_key)
                        best_val = v; best_key = key; best_pair = (gi, gj)
                    end
                end
            end
            gi, gj = best_pair
            merged = vcat(groups_g[gi], groups_g[gj])
            sort!(merged)
            deleteat!(groups_g, gj)
            deleteat!(groups_g, gi)
            push!(groups_g, merged)
        end
        @assert length(groups_g)==7
        # group task: map node -> group index
        node_to_group = fill(-1, 25)
        for (gi, g) in enumerate(groups_g)
            for node in g; node_to_group[node+1]=gi; end
        end
        group_task = fill(-1, 7)
        for gi in 1:7
            counts = zeros(Int, 8)
            for (pos, w) in enumerate(train_wins)
                if node_to_group[w+1]==gi
                    counts[tasks[train_idx[pos]]] += 1
                end
            end
            if sum(counts)>0
                bt=1; bc=-1
                for tsk in 1:7
                    if counts[tsk]>bc; bc=counts[tsk]; bt=tsk; end
                end
                group_task[gi]=bt
            end
        end
        for (pos, w) in enumerate(test_wins)
            gi = node_to_group[w+1]
            if group_task[gi]!=-1 && group_task[gi]==tasks[test_idx[pos]]
                right_by_group += 1
            end
        end
    end

    results = Dict(
        "quantization_error" => qe,
        "topographic_error" => te,
        "empty_nodes" => empty_nodes,
        "fold0_quantization_error" => fold0_qe,
        "right_by_node" => right_by_node,
        "right_by_group" => right_by_group
    )
    # manual JSON with full precision
    function fmt(x)
        return repr(x)
    end
    txt = "{\"quantization_error\": $(fmt(qe)), \"topographic_error\": $(fmt(te)), \"empty_nodes\": $(empty_nodes), \"fold0_quantization_error\": $(fmt(fold0_qe)), \"right_by_node\": $(right_by_node), \"right_by_group\": $(right_by_group)}"
    write("results.json", txt)
    println(txt)
end

main()
