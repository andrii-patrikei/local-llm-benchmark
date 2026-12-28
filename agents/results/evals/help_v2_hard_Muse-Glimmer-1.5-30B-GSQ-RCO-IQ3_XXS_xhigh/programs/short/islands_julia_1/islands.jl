const NC = 20480
const NR = 20481
const HALF = 10241
const WP = NC ÷ 64
const BLOCK_SIZE = 10

@inline function inside_disk(X::Int64, Y::Int64)::Bool
    dx = X + 8192
    if dx < -2048 || dx > 2048 || Y < -2048 || Y > 2048
        return false
    end
    return dx * dx + Y * Y < Int64(2048) * Int64(2048)
end

@inline function inside_cardioid(X::Int64, Y::Int64)::Bool
    if X < -6144 || X > 3072 || Y < -6144 || Y > 6144
        return false
    end
    U = X - 2048
    a = U * U + Y * Y
    return a * (a + Int64(8192) * U) < (Y * Y) * Int64(16777216)
end

@inline function escape_count(x::Float64, y::Float64)::Int32
    re = 0.0
    im = 0.0
    for step in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        re = new_re
        im = new_im
        if new_re * new_re + new_im * new_im > 4.0
            return Int32(step)
        end
    end
    return Int32(0)
end

function process_rows(start::Int, stop::Int, half_land::Vector{UInt64},
                      block_sums::Vector{Int64}, axis_sums::Vector{Int64}, b::Int)
    local_sum::Int64 = 0
    local_axis_sum::Int64 = 0
    for i in start:stop
        Y::Int64 = Int64(10240 - i)
        y = (10240 - i) / 8192.0
        row_base = i * WP
        x = -2.0
        for w in 0:(WP - 1)
            word::UInt64 = UInt64(0)
            for bit in 0:63
                j = w * 64 + bit
                X::Int64 = Int64(j - 16384)
                if inside_disk(X, Y) || inside_cardioid(X, Y)
                    word |= UInt64(1) << bit
                else
                    cnt = escape_count(x, y)
                    if cnt == 0
                        word |= UInt64(1) << bit
                    else
                        local_sum += Int64(cnt)
                        if i == 10240
                            local_axis_sum += Int64(cnt)
                        end
                    end
                end
                x += 1.0 / 8192.0
            end
            @inbounds half_land[row_base + w + 1] = word
        end
    end
    @inbounds block_sums[b + 1] = local_sum
    @inbounds axis_sums[b + 1] = local_axis_sum
end

function compute_half()
    half_land = zeros(UInt64, HALF * WP)
    nb = (HALF + BLOCK_SIZE - 1) ÷ BLOCK_SIZE
    block_sums = zeros(Int64, nb)
    axis_sums = zeros(Int64, nb)
    order = Vector{Int}(undef, nb)
    idx = 1
    for k in 0:(nb - 1)÷2
        if idx <= nb
            order[idx] = k
            idx += 1
        end
        if idx <= nb
            order[idx] = nb - 1 - k
            idx += 1
        end
    end
    Threads.@threads for t in 1:nb
        b = order[t]
        start = b * BLOCK_SIZE
        stop = min(start + BLOCK_SIZE - 1, HALF - 1)
        process_rows(start, stop, half_land, block_sums, axis_sums, b)
    end
    return half_land, block_sums, axis_sums
end

function build_full(half_land::Vector{UInt64})
    full_land = zeros(UInt64, NR * WP)
    for i in 0:(HALF - 1)
        base_src = i * WP
        base_dst = i * WP
        for w in 1:WP
            @inbounds full_land[base_dst + w] = half_land[base_src + w]
        end
    end
    for i in HALF:(NR - 1)
        src = 20480 - i
        base_src = src * WP
        base_dst = i * WP
        for w in 1:WP
            @inbounds full_land[base_dst + w] = half_land[base_src + w]
        end
    end
    return full_land
end

@inline function find_root(parent::Vector{Int32}, x::Int32)::Int32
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

@inline function union_labels(parent::Vector{Int32}, rank::Vector{Int32}, a::Int32, b::Int32)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra != rb
        if rank[ra] < rank[rb]
            parent[ra] = rb
        elseif rank[ra] > rank[rb]
            parent[rb] = ra
        else
            parent[rb] = ra
            rank[ra] += 1
        end
    end
end

function first_pass(land::Vector{UInt64}, nr::Int, nc::Int, wp::Int)
    parent = Vector{Int32}()
    rank = Vector{Int32}()
    prev_labels = zeros(Int32, nc)
    cur_labels = zeros(Int32, nc)
    for i in 0:(nr - 1)
        prev_label::Int32 = Int32(0)
        prev_j = -2
        for w in 0:(wp - 1)
            @inbounds word = land[i * wp + w + 1]
            up_word::UInt64 = i == 0 ? UInt64(0) : @inbounds land[(i - 1) * wp + w + 1]
            while word != 0
                bit = trailing_zeros(word)
                j = w * 64 + bit
                word &= word - 1
                up_label::Int32 = Int32(0)
                if ((up_word >> bit) & UInt64(1)) != UInt64(0)
                    @inbounds up_label = prev_labels[j + 1]
                end
                left_label::Int32 = j == prev_j + 1 ? prev_label : Int32(0)
                if up_label != 0 && left_label != 0
                    label = up_label
                    union_labels(parent, rank, up_label, left_label)
                elseif up_label != 0
                    label = up_label
                elseif left_label != 0
                    label = left_label
                else
                    label = Int32(length(parent) + 1)
                    push!(parent, label)
                    push!(rank, Int32(0))
                end
                @inbounds cur_labels[j + 1] = label
                prev_label = label
                prev_j = j
            end
        end
        tmp = prev_labels
        prev_labels = cur_labels
        cur_labels = tmp
    end
    return parent, rank
end

function second_pass(land::Vector{UInt64}, nr::Int, nc::Int, wp::Int, parent::Vector{Int32})
    nlab = length(parent)
    records = Vector{NamedTuple{(:size, :left, :right, :top, :bottom, :disc),
                                Tuple{Int64, Int32, Int32, Int32, Int32, Int32}}}()
    if nlab == 0
        return records
    end
    sz = zeros(Int64, nlab)
    left_arr = fill(Int32(nc), nlab)
    right_arr = fill(Int32(-1), nlab)
    top_arr = fill(Int32(nr), nlab)
    bottom_arr = fill(Int32(-1), nlab)
    disc_arr = zeros(Int32, nlab)
    disc_counter::Int32 = Int32(0)
    next_label::Int32 = Int32(1)
    prev_labels = zeros(Int32, nc)
    cur_labels = zeros(Int32, nc)
    for i in 0:(nr - 1)
        prev_label::Int32 = Int32(0)
        prev_j = -2
        for w in 0:(wp - 1)
            @inbounds word = land[i * wp + w + 1]
            up_word::UInt64 = i == 0 ? UInt64(0) : @inbounds land[(i - 1) * wp + w + 1]
            while word != 0
                bit = trailing_zeros(word)
                j = w * 64 + bit
                word &= word - 1
                up_label::Int32 = Int32(0)
                if ((up_word >> bit) & UInt64(1)) != UInt64(0)
                    @inbounds up_label = prev_labels[j + 1]
                end
                left_label::Int32 = j == prev_j + 1 ? prev_label : Int32(0)
                if up_label != 0
                    label = up_label
                elseif left_label != 0
                    label = left_label
                else
                    label = next_label
                    next_label += 1
                end
                @inbounds cur_labels[j + 1] = label
                prev_label = label
                prev_j = j
                root = find_root(parent, label)
                if sz[root] == 0
                    disc_counter += 1
                    disc_arr[root] = disc_counter
                end
                sz[root] += 1
                if Int32(j) < left_arr[root]
                    left_arr[root] = Int32(j)
                end
                if Int32(j) > right_arr[root]
                    right_arr[root] = Int32(j)
                end
                if Int32(i) < top_arr[root]
                    top_arr[root] = Int32(i)
                end
                if Int32(i) > bottom_arr[root]
                    bottom_arr[root] = Int32(i)
                end
            end
        end
        tmp = prev_labels
        prev_labels = cur_labels
        cur_labels = tmp
    end
    for r in 1:nlab
        if sz[r] > 0
            push!(records, (size = sz[r], left = left_arr[r], right = right_arr[r],
                            top = top_arr[r], bottom = bottom_arr[r], disc = disc_arr[r]))
        end
    end
    return records
end

function main()
    half_land, block_sums, axis_sums = compute_half()
    half_sum = sum(block_sums)
    axis_sum = sum(axis_sums)
    total_water = 2 * half_sum - axis_sum
    land_half = Int64(0)
    for w in half_land
        land_half += Int64(count_ones(w))
    end
    land_axis = Int64(0)
    base_axis = 10240 * WP
    for w in 1:WP
        land_axis += Int64(count_ones(@inbounds half_land[base_axis + w]))
    end
    land_total = 2 * land_half - land_axis
    full_land = build_full(half_land)
    parent, rank = first_pass(full_land, NR, NC, WP)
    records = second_pass(full_land, NR, NC, WP, parent)
    islands_total = length(records)
    single_count = 0
    for r in records
        if r.size == 1
            single_count += 1
        end
    end
    sort!(records, lt = (a, b) -> begin
        if a.size != b.size
            return a.size > b.size
        end
        if a.top != b.top
            return a.top < b.top
        end
        if a.left != b.left
            return a.left < b.left
        end
        return a.disc < b.disc
    end)
    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        nwrite = min(200, length(records))
        for k in 1:nwrite
            r = records[k]
            println(io, "$(r.size),$(r.left),$(r.right),$(r.top),$(r.bottom)")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"land\": $(land_total), \"islands\": $(islands_total), \"single\": $(single_count), \"total\": $(total_water)}")
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
