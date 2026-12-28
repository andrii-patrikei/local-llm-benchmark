const WCOLS = 20480
const HUP = 10241
const AXIS_ROW = 10240
const FULL_MIRROR = 20480

@inline function cardioid_test(x::Float64, y::Float64)
    a = 1.0 - 4.0 * x
    b = -4.0 * y
    r = sqrt(a * a + b * b)
    v = r * r - 2.0 * r - 2.0 * a
    return v < -1e-4
end

@inline function period2_test(x::Float64, y::Float64)
    dx = x + 1.0
    return dx * dx + y * y < 0.0625 - 1e-4
end

function classify_point(x::Float64, y::Float64)
    if -0.75 <= x <= 0.375 && y <= 0.65 && cardioid_test(x, y)
        return true, 0
    elseif -1.25 <= x <= -0.75 && y <= 0.25 && period2_test(x, y)
        return true, 0
    end
    re = 0.0
    im = 0.0
    for step in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return false, step
        end
        re = new_re
        im = new_im
    end
    return true, 0
end

function process_block(block::Int, nb::Int, xs::Vector{Float64}, ys::Vector{Float64}, land::Vector{UInt8}, stats::Vector{Any})
    H = length(ys)
    i_start = div((block - 1) * H, nb)
    i_end = div(block * H, nb) - 1
    land_strict = Int64(0)
    land_axis = Int64(0)
    water_strict = Int64(0)
    water_axis = Int64(0)
    @inbounds for i in i_start:i_end
        y = ys[i + 1]
        base = i * WCOLS
        for j in 0:WCOLS - 1
            is_land, cnt = classify_point(xs[j + 1], y)
            land[base + j + 1] = is_land ? UInt8(1) : UInt8(0)
            if is_land
                if i == AXIS_ROW
                    land_axis += 1
                else
                    land_strict += 1
                end
            else
                if i == AXIS_ROW
                    water_axis += cnt
                else
                    water_strict += cnt
                end
            end
        end
    end
    stats[block] = (land_strict, land_axis, water_strict, water_axis)
end

@inline function find_root(parent::Vector{Int32}, x::Int32)
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

function label_components(land::Vector{UInt8}, W::Int, H::Int, axis_row::Int)
    parent = Int32[]
    sz = Int32[]
    left = UInt16[]
    right = UInt16[]
    top = UInt16[]
    bottom = UInt16[]
    axis_cnt = Int32[]
    prev = Vector{Int32}(undef, W)
    cur = Vector{Int32}(undef, W)
    fill!(prev, Int32(0))
    @inbounds for i in 0:H - 1
        for j in 0:W - 1
            idx = i * W + j + 1
            if land[idx] == 0
                cur[j + 1] = Int32(0)
                continue
            end
            left_id = j > 0 ? cur[j] : Int32(0)
            up_id = prev[j + 1]
            if left_id == 0 && up_id == 0
                new_id = Int32(length(parent) + 1)
                push!(parent, new_id)
                push!(sz, Int32(1))
                push!(left, UInt16(j))
                push!(right, UInt16(j))
                push!(top, UInt16(i))
                push!(bottom, UInt16(i))
                push!(axis_cnt, i == axis_row ? Int32(1) : Int32(0))
                cur[j + 1] = new_id
            elseif up_id == 0
                root = find_root(parent, left_id)
                sz[root] += 1
                if j < left[root]; left[root] = UInt16(j); end
                if j > right[root]; right[root] = UInt16(j); end
                if i < top[root]; top[root] = UInt16(i); end
                if i > bottom[root]; bottom[root] = UInt16(i); end
                if i == axis_row; axis_cnt[root] += 1; end
                cur[j + 1] = root
            elseif left_id == 0
                root = find_root(parent, up_id)
                sz[root] += 1
                if j < left[root]; left[root] = UInt16(j); end
                if j > right[root]; right[root] = UInt16(j); end
                if i < top[root]; top[root] = UInt16(i); end
                if i > bottom[root]; bottom[root] = UInt16(i); end
                if i == axis_row; axis_cnt[root] += 1; end
                cur[j + 1] = root
            else
                r1 = find_root(parent, left_id)
                r2 = find_root(parent, up_id)
                if r1 == r2
                    sz[r1] += 1
                    if j < left[r1]; left[r1] = UInt16(j); end
                    if j > right[r1]; right[r1] = UInt16(j); end
                    if i < top[r1]; top[r1] = UInt16(i); end
                    if i > bottom[r1]; bottom[r1] = UInt16(i); end
                    if i == axis_row; axis_cnt[r1] += 1; end
                    cur[j + 1] = r1
                else
                    if sz[r1] >= sz[r2]
                        new_root = r1
                        child = r2
                    else
                        new_root = r2
                        child = r1
                    end
                    parent[child] = new_root
                    sz[new_root] += sz[child]
                    if left[child] < left[new_root]; left[new_root] = left[child]; end
                    if right[child] > right[new_root]; right[new_root] = right[child]; end
                    if top[child] < top[new_root]; top[new_root] = top[child]; end
                    if bottom[child] > bottom[new_root]; bottom[new_root] = bottom[child]; end
                    axis_cnt[new_root] += axis_cnt[child]
                    sz[new_root] += 1
                    if j < left[new_root]; left[new_root] = UInt16(j); end
                    if j > right[new_root]; right[new_root] = UInt16(j); end
                    if i < top[new_root]; top[new_root] = UInt16(i); end
                    if i > bottom[new_root]; bottom[new_root] = UInt16(i); end
                    if i == axis_row; axis_cnt[new_root] += 1; end
                    cur[j + 1] = new_root
                end
            end
        end
        prev, cur = cur, prev
    end
    comps = Tuple{Int,Int,Int,Int,Int,Int}[]
    for id in 1:length(parent)
        if parent[id] == id
            push!(comps, (Int(sz[id]), Int(left[id]), Int(right[id]), Int(top[id]), Int(bottom[id]), Int(axis_cnt[id])))
        end
    end
    return comps
end

function expand_islands(comps::Vector{Tuple{Int,Int,Int,Int,Int,Int}}, axis_row::Int)
    mirror = 2 * axis_row
    islands = Tuple{Int,Int,Int,Int,Int}[]
    islands_count = Int64(0)
    single_count = Int64(0)
    for comp in comps
        size, l, r, t, b, axis = comp
        u = size - axis
        if axis == 0
            push!(islands, (u, l, r, t, b))
            push!(islands, (u, l, r, mirror - b, mirror - t))
            islands_count += 2
            if u == 1
                single_count += 2
            end
        else
            full_size = 2 * u + axis
            full_top = min(t, mirror - b)
            full_bottom = max(b, mirror - t)
            push!(islands, (full_size, l, r, full_top, full_bottom))
            islands_count += 1
            if full_size == 1
                single_count += 1
            end
        end
    end
    return islands, islands_count, single_count
end

function island_less(a::Tuple{Int,Int,Int,Int,Int}, b::Tuple{Int,Int,Int,Int,Int})
    if a[1] != b[1]
        return a[1] > b[1]
    end
    if a[4] != b[4]
        return a[4] < b[4]
    end
    if a[2] != b[2]
        return a[2] < b[2]
    end
    if a[3] != b[3]
        return a[3] < b[3]
    end
    return a[5] < b[5]
end

function main()
    xs = Vector{Float64}(undef, WCOLS)
    for j in 0:WCOLS - 1
        xs[j + 1] = -2.0 + j / 8192.0
    end
    ys = Vector{Float64}(undef, HUP)
    for i in 0:HUP - 1
        ys[i + 1] = (AXIS_ROW - i) / 8192.0
    end
    land = Vector{UInt8}(undef, WCOLS * HUP)
    nb = 256
    stats = Vector{Any}(undef, nb)
    counter = Threads.Atomic{Int}(0)
    Threads.@threads for _ in 1:Threads.nthreads()
        while true
            idx = Threads.atomic_add!(counter, 1)
            if idx >= nb
                break
            end
            process_block(idx + 1, nb, xs, ys, land, stats)
        end
    end
    land_strict = Int64(0)
    land_axis = Int64(0)
    water_strict = Int64(0)
    water_axis = Int64(0)
    for s in stats
        land_strict += s[1]
        land_axis += s[2]
        water_strict += s[3]
        water_axis += s[4]
    end
    full_land = 2 * land_strict + land_axis
    full_total = 2 * water_strict + water_axis
    comps = label_components(land, WCOLS, HUP, AXIS_ROW)
    islands, islands_count, single_count = expand_islands(comps, AXIS_ROW)
    sort!(islands, lt=island_less)
    n_out = min(200, length(islands))
    open("islands.csv", "w") do io
        write(io, "size,left,right,top,bottom\n")
        for k in 1:n_out
            sz, l, r, t, b = islands[k]
            write(io, string(sz, ",", l, ",", r, ",", t, ",", b, "\n"))
        end
    end
    open("results.json", "w") do io
        write(io, "{\"land\": " * string(full_land) * ", \"islands\": " * string(islands_count) * ", \"single\": " * string(single_count) * ", \"total\": " * string(full_total) * "}\n")
    end
end

main()
