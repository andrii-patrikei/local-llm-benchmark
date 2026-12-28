const NCOLS = 20480
const NTOPROWS = 10241  # rows 0..10240, y >= 0
const NFULLROWS = 20481

@inline function classify(x::Float64, y::Float64)::Int32
    # 0 = land, otherwise escape count 1..1000
    # Main cardioid interior: attracting fixed point, orbit of 0 converges.
    # Test derived from |1 - sqrt(1-4c)| < 1  <=>  16*(x^2+y^2)-1 < 2*sqrt((1-4x)^2+16y^2)
    # Margin 1e-6 is far above rounding error (x,y are exact dyadic rationals,
    # squares are exact) and only excludes a negligible shell near the boundary.
    if -0.75 <= x <= 0.25 && -0.5 <= y <= 0.5
        a = 16.0 * (x * x + y * y) - 1.0
        r = sqrt((1.0 - 4.0 * x) * (1.0 - 4.0 * x) + 16.0 * y * y)
        if a < 2.0 * r - 1e-6
            return Int32(0)
        end
    end
    # Period-2 bulb: disk centre -1, radius 1/4. Attracting 2-cycle.
    if -1.25 <= x <= -0.75 && -0.25 <= y <= 0.25
        dx = x + 1.0
        if dx * dx + y * y < 0.0625 - 1e-6
            return Int32(0)
        end
    end
    re = 0.0
    im = 0.0
    for k in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        re = new_re
        im = new_im
        if re * re + im * im > 4.0
            return Int32(k)
        end
    end
    return Int32(0)
end

function compute_top_half(land::Array{UInt8,2}, xs::Vector{Float64},
                         row_land::Vector{Int64}, row_water::Vector{Int64})
    Threads.@threads for ri in 1:NTOPROWS
        i = ri - 1  # row index 0-based, top row is 0
        y = (10240 - i) / 8192.0
        land_row = Int64(0)
        water_sum = Int64(0)
        @inbounds for j in 1:NCOLS
            c = classify(xs[j], y)
            if c == 0
                land[j, ri] = UInt8(1)
                land_row += 1
            else
                land[j, ri] = UInt8(0)
                water_sum += Int64(c)
            end
        end
        row_land[ri] = land_row
        row_water[ri] = water_sum
    end
    return nothing
end

@inline function find_root(parent::Vector{Int32}, x::Int32)::Int32
    root = x
    while parent[root] != root
        root = parent[root]
    end
    # path compression
    while parent[x] != root
        nxt = parent[x]
        parent[x] = root
        x = nxt
    end
    return root
end

@inline function union_roots(parent::Vector{Int32}, size_arr::Vector{Int64},
                             left_arr::Vector{Int32}, right_arr::Vector{Int32},
                             top_arr::Vector{Int32}, bottom_arr::Vector{Int32},
                             a::Int32, b::Int32)::Int32
    # a and b are roots, distinct. Attach smaller into larger.
    if size_arr[a] < size_arr[b]
        a, b = b, a
    end
    parent[b] = a
    size_arr[a] += size_arr[b]
    if left_arr[b] < left_arr[a]; left_arr[a] = left_arr[b]; end
    if right_arr[b] > right_arr[a]; right_arr[a] = right_arr[b]; end
    if top_arr[b] < top_arr[a]; top_arr[a] = top_arr[b]; end
    if bottom_arr[b] > bottom_arr[a]; bottom_arr[a] = bottom_arr[b]; end
    return a
end

struct IslandRec
    size::Int64
    left::Int32
    right::Int32
    top::Int32
    bottom::Int32
end

function ccl_scan(land::Array{UInt8,2})
    parent = Vector{Int32}()
    size_arr = Vector{Int64}()
    left_arr = Vector{Int32}()
    right_arr = Vector{Int32}()
    top_arr = Vector{Int32}()
    bottom_arr = Vector{Int32}()
    next_label = Int32(1)

    prev_label = zeros(Int32, NCOLS)
    cur_label = zeros(Int32, NCOLS)

    for i in 0:(NFULLROWS - 1)
        # top-half row index (1-based) mirroring y -> -y
        ri = i <= 10240 ? i + 1 : (20480 - i) + 1
        @inbounds for j in 1:NCOLS
            if land[j, ri] == UInt8(0)
                cur_label[j] = Int32(0)
                continue
            end
            left_root = Int32(0)
            if j > 1 && cur_label[j - 1] != Int32(0)
                left_root = find_root(parent, cur_label[j - 1])
            end
            up_root = Int32(0)
            if prev_label[j] != Int32(0)
                up_root = find_root(parent, prev_label[j])
            end
            if left_root == Int32(0) && up_root == Int32(0)
                id = next_label
                next_label += Int32(1)
                push!(parent, id)
                push!(size_arr, Int64(1))
                push!(left_arr, Int32(j - 1))
                push!(right_arr, Int32(j - 1))
                push!(top_arr, Int32(i))
                push!(bottom_arr, Int32(i))
                cur_label[j] = id
            elseif left_root != Int32(0) && up_root == Int32(0)
                size_arr[left_root] += Int64(1)
                if Int32(j - 1) < left_arr[left_root]; left_arr[left_root] = Int32(j - 1); end
                if Int32(j - 1) > right_arr[left_root]; right_arr[left_root] = Int32(j - 1); end
                if Int32(i) < top_arr[left_root]; top_arr[left_root] = Int32(i); end
                if Int32(i) > bottom_arr[left_root]; bottom_arr[left_root] = Int32(i); end
                cur_label[j] = left_root
            elseif up_root != Int32(0) && left_root == Int32(0)
                size_arr[up_root] += Int64(1)
                if Int32(j - 1) < left_arr[up_root]; left_arr[up_root] = Int32(j - 1); end
                if Int32(j - 1) > right_arr[up_root]; right_arr[up_root] = Int32(j - 1); end
                if Int32(i) < top_arr[up_root]; top_arr[up_root] = Int32(i); end
                if Int32(i) > bottom_arr[up_root]; bottom_arr[up_root] = Int32(i); end
                cur_label[j] = up_root
            else
                if left_root == up_root
                    size_arr[left_root] += Int64(1)
                    if Int32(j - 1) < left_arr[left_root]; left_arr[left_root] = Int32(j - 1); end
                    if Int32(j - 1) > right_arr[left_root]; right_arr[left_root] = Int32(j - 1); end
                    if Int32(i) < top_arr[left_root]; top_arr[left_root] = Int32(i); end
                    if Int32(i) > bottom_arr[left_root]; bottom_arr[left_root] = Int32(i); end
                    cur_label[j] = left_root
                else
                    new_root = union_roots(parent, size_arr, left_arr, right_arr,
                                           top_arr, bottom_arr, left_root, up_root)
                    size_arr[new_root] += Int64(1)
                    if Int32(j - 1) < left_arr[new_root]; left_arr[new_root] = Int32(j - 1); end
                    if Int32(j - 1) > right_arr[new_root]; right_arr[new_root] = Int32(j - 1); end
                    if Int32(i) < top_arr[new_root]; top_arr[new_root] = Int32(i); end
                    if Int32(i) > bottom_arr[new_root]; bottom_arr[new_root] = Int32(i); end
                    cur_label[j] = new_root
                end
            end
        end
        # swap prev and cur for next row
        prev_label, cur_label = cur_label, prev_label
    end

    islands = Vector{IslandRec}()
    for id in 1:(next_label - 1)
        if parent[id] == id
            push!(islands, IslandRec(size_arr[id], left_arr[id], right_arr[id],
                                     top_arr[id], bottom_arr[id]))
        end
    end
    return islands
end

function write_results(islands::Vector{IslandRec}, land::Int64, total::Int64)
    single = Int64(0)
    for rec in islands
        if rec.size == 1
            single += 1
        end
    end
    # Sort: size descending, top ascending, left ascending.
    sort!(islands; lt = (a, b) -> begin
        if a.size != b.size; return a.size > b.size; end
        if a.top != b.top; return a.top < b.top; end
        if a.left != b.left; return a.left < b.left; end
        return false
    end)
    nwrite = min(length(islands), 200)
    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:nwrite
            rec = islands[k]
            println(io, "$(rec.size),$(rec.left),$(rec.right),$(rec.top),$(rec.bottom)")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"land\": $land, \"islands\": $(length(islands)), \"single\": $single, \"total\": $total}")
    end
    return nothing
end

function main()
    xs = Vector{Float64}(undef, NCOLS)
    for j in 1:NCOLS
        xs[j] = -2.0 + (j - 1) / 8192.0
    end
    land = Array{UInt8}(undef, NCOLS, NTOPROWS)
    row_land = Vector{Int64}(undef, NTOPROWS)
    row_water = Vector{Int64}(undef, NTOPROWS)
    compute_top_half(land, xs, row_land, row_water)

    # Totals using symmetry: rows 0..10239 occur twice, row 10240 once.
    land_total = 2 * sum(row_land[1:10240]) + row_land[10241]
    total_water = 2 * sum(row_water[1:10240]) + row_water[10241]

    islands = ccl_scan(land)
    write_results(islands, land_total, total_water)
    return nothing
end

main()
