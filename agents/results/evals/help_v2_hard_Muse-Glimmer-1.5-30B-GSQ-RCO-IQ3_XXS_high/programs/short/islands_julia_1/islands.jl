const W = 20480
const H = 20481
const HALF_ROWS = 10241          # rows 0..10240
const MAX_ITER = 1000

# Escape count for one point. Returns 0 for land, otherwise the first
# step (1..1000) after which |z| > 2. The iteration is done in double
# precision in exactly the required order. If the (floating point)
# state repeats a previous state, the sequence is periodic from then
# on and can never escape, so the point is land.
function escape_count(x::Float64, y::Float64)
    re = 0.0
    im = 0.0
    # h1..h8 are the previous states: h1 is the state one step ago,
    # h2 two steps ago, and so on. Initially all are 0, which is the
    # initial state itself, so a return to 0 is also a repetition.
    h1r = 0.0; h1i = 0.0
    h2r = 0.0; h2i = 0.0
    h3r = 0.0; h3i = 0.0
    h4r = 0.0; h4i = 0.0
    h5r = 0.0; h5i = 0.0
    h6r = 0.0; h6i = 0.0
    h7r = 0.0; h7i = 0.0
    h8r = 0.0; h8i = 0.0
    for k in 1:MAX_ITER
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return k
        end
        if new_re == re && new_im == im
            return 0
        end
        if new_re == h1r && new_im == h1i
            return 0
        end
        if new_re == h2r && new_im == h2i
            return 0
        end
        if new_re == h3r && new_im == h3i
            return 0
        end
        if new_re == h4r && new_im == h4i
            return 0
        end
        if new_re == h5r && new_im == h5i
            return 0
        end
        if new_re == h6r && new_im == h6i
            return 0
        end
        if new_re == h7r && new_im == h7i
            return 0
        end
        if new_re == h8r && new_im == h8i
            return 0
        end
        h8r = h7r; h8i = h7i
        h7r = h6r; h7i = h6i
        h6r = h5r; h6i = h5i
        h5r = h4r; h5i = h4i
        h4r = h3r; h4i = h3i
        h3r = h2r; h3i = h2i
        h2r = h1r; h2i = h1i
        h1r = re; h1i = im
        re = new_re
        im = new_im
    end
    return 0
end

# Fill land[j+1, i+1] for rows i = 0..10240. The first array index
# is the column j, the second is the row i, so scanning a row in
# increasing j walks consecutive memory. Rows are visited in a
# permuted order (step 1024 modulo 10241, a permutation because
# 10241 is odd) so that the contiguous blocks handed to threads by
# @threads contain a mixture of cheap and expensive rows.
# Returns (land count, water escape-count sum) over the half grid.
function compute_upper_half(land::Array{Bool, 2})
    tls_land = zeros(Int64, Threads.maxthreadid())
    tls_water = zeros(Int64, Threads.maxthreadid())
    Threads.@threads for k in 0:HALF_ROWS - 1
        i = (k * 1024) % HALF_ROWS
        y = (10240.0 - Float64(i)) / 8192.0
        local_land = Int64(0)
        local_water = Int64(0)
        for j in 0:W - 1
            x = -2.0 + Float64(j) / 8192.0
            c = escape_count(x, y)
            if c == 0
                land[j + 1, i + 1] = true
                local_land += 1
            else
                land[j + 1, i + 1] = false
                local_water += c
            end
        end
        tid = Threads.threadid()
        tls_land[tid] += local_land
        tls_water[tid] += local_water
    end
    return (sum(tls_land), sum(tls_water))
end

# Land and water counts for the real-axis row (row 10240, y = 0).
function axis_row_stats()
    land_cnt = Int64(0)
    water_cnt = Int64(0)
    for j in 0:W - 1
        x = -2.0 + Float64(j) / 8192.0
        c = escape_count(x, 0.0)
        if c == 0
            land_cnt += 1
        else
            water_cnt += c
        end
    end
    return (land_cnt, water_cnt)
end

@inline function find_root(parent::Vector{Int32}, x::Int32)
    root = x
    while parent[root] != root
        root = parent[root]
    end
    while parent[x] != x
        nxt = parent[x]
        parent[x] = root
        x = nxt
    end
    return root
end

# Merge the components of two labels, returning the surviving root.
# The surviving root keeps the merged size and bounding box.
@inline function merge_labels(left_id::Int32, up_id::Int32,
                             parent::Vector{Int32}, sz::Vector{Int64},
                             leftv::Vector{Int32}, rightv::Vector{Int32},
                             topv::Vector{Int32}, bottomv::Vector{Int32})
    ra = find_root(parent, left_id)
    rb = find_root(parent, up_id)
    if ra == rb
        return ra
    end
    parent[rb] = ra
    sz[ra] += sz[rb]
    if leftv[rb] < leftv[ra]
        leftv[ra] = leftv[rb]
    end
    if rightv[rb] > rightv[ra]
        rightv[ra] = rightv[rb]
    end
    if topv[rb] < topv[ra]
        topv[ra] = topv[rb]
    end
    if bottomv[rb] > bottomv[ra]
        bottomv[ra] = bottomv[rb]
    end
    return ra
end

# Single scan, top to bottom, left to right. Only the previous row
# of provisional labels is kept. A land cell takes the label of its
# left or upper neighbour, creates a new label if it has none, or
# merges the two neighbours' components if both are present. Size
# and bounding box are maintained at component roots as cells are
# added, so no second pass over the grid is needed. Rows below
# the axis reuse the mirrored upper-half row (escape counts and
# land are the same for y and -y).
# Returns (land, n_islands, n_single, top200).
function label_islands(land::Array{Bool, 2}, w::Int, h::Int, axis::Int)
    prev_labels = zeros(Int32, w)
    cur_labels = zeros(Int32, w)
    parent = Vector{Int32}()
    sz = Vector{Int64}()
    leftv = Vector{Int32}()
    rightv = Vector{Int32}()
    topv = Vector{Int32}()
    bottomv = Vector{Int32}()

    land_total = Int64(0)

    for i in 0:h - 1
        row_idx = i <= axis ? i + 1 : (2 * axis - i) + 1
        left_label = Int32(0)
        for j in 0:w - 1
            if !land[j + 1, row_idx]
                cur_labels[j + 1] = Int32(0)
                left_label = Int32(0)
                continue
            end
            land_total += 1
            up_label = prev_labels[j + 1]
            if left_label == 0 && up_label == 0
                new_id = Int32(length(parent) + 1)
                push!(parent, new_id)
                push!(sz, Int64(1))
                push!(leftv, Int32(j))
                push!(rightv, Int32(j))
                push!(topv, Int32(i))
                push!(bottomv, Int32(i))
                cur_labels[j + 1] = new_id
                left_label = new_id
            elseif left_label == 0
                root = find_root(parent, up_label)
                sz[root] += 1
                if j < leftv[root]
                    leftv[root] = Int32(j)
                end
                if j > rightv[root]
                    rightv[root] = Int32(j)
                end
                if i < topv[root]
                    topv[root] = Int32(i)
                end
                if i > bottomv[root]
                    bottomv[root] = Int32(i)
                end
                cur_labels[j + 1] = root
                left_label = root
            elseif up_label == 0
                root = find_root(parent, left_label)
                sz[root] += 1
                if j < leftv[root]
                    leftv[root] = Int32(j)
                end
                if j > rightv[root]
                    rightv[root] = Int32(j)
                end
                if i < topv[root]
                    topv[root] = Int32(i)
                end
                if i > bottomv[root]
                    bottomv[root] = Int32(i)
                end
                cur_labels[j + 1] = root
                left_label = root
            elseif left_label == up_label
                root = find_root(parent, left_label)
                sz[root] += 1
                if j < leftv[root]
                    leftv[root] = Int32(j)
                end
                if j > rightv[root]
                    rightv[root] = Int32(j)
                end
                if i < topv[root]
                    topv[root] = Int32(i)
                end
                if i > bottomv[root]
                    bottomv[root] = Int32(i)
                end
                cur_labels[j + 1] = root
                left_label = root
            else
                root = merge_labels(left_label, up_label, parent, sz,
                                   leftv, rightv, topv, bottomv)
                sz[root] += 1
                if j < leftv[root]
                    leftv[root] = Int32(j)
                end
                if j > rightv[root]
                    rightv[root] = Int32(j)
                end
                if i < topv[root]
                    topv[root] = Int32(i)
                end
                if i > bottomv[root]
                    bottomv[root] = Int32(i)
                end
                cur_labels[j + 1] = root
                left_label = root
            end
        end
        prev_labels, cur_labels = cur_labels, prev_labels
    end

    n_islands = Int64(0)
    n_single = Int64(0)
    roots = NamedTuple{(:size, :left, :right, :top, :bottom),
                       Tuple{Int64, Int32, Int32, Int32, Int32}}[]
    for id in 1:length(parent)
        if parent[id] == id
            n_islands += 1
            if sz[id] == 1
                n_single += 1
            end
            push!(roots, (size = sz[id], left = leftv[id],
                          right = rightv[id], top = topv[id],
                          bottom = bottomv[id]))
        end
    end
    sort!(roots, by = r -> (-r.size, r.top, r.left))
    top200 = roots[1:min(200, length(roots))]
    return (land_total, n_islands, n_single, top200)
end

function write_results(land::Int64, n_islands::Int64, n_single::Int64,
                      total_water::Int64, top200)
    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for r in top200
            println(io, "$(r.size),$(r.left),$(r.right),$(r.top),$(r.bottom)")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"land\": $(land), \"islands\": $(n_islands), \"single\": $(n_single), \"total\": $(total_water)}")
    end
end

function main()
    land = Array{Bool, 2}(undef, W, HALF_ROWS)
    land_upper, water_upper = compute_upper_half(land)
    land_axis, water_axis = axis_row_stats()
    # The lower half mirrors the upper half, except for the axis row.
    total_water = 2 * water_upper - water_axis
    land_total, n_islands, n_single, top200 = label_islands(land, W, H, 10240)
    # Cross-check the land count from the scan against the symmetry
    # formula; they must agree.
    if land_total != 2 * land_upper - land_axis
        error("land count mismatch: scan=$(land_total) formula=$(2 * land_upper - land_axis)")
    end
    write_results(land_total, n_islands, n_single, total_water, top200)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
