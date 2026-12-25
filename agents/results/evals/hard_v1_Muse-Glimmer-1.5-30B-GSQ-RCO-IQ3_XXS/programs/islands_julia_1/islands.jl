using Printf

const W = 20480
const H = 20481
const HALF_ROWS = 10241  # rows 0..10240 (y >= 0)

# Rigorous interior tests (with a safety margin far above rounding error).
# Period-2 bulb: disk |c+1| < 1/4.
# Main cardioid: with s = sqrt(1-4c) (principal), |1-s| < 1  <=>  |s|^2 < 2*Re(s).
# |s|^2 = r = hypot(1-4x, -4y), Re(s)^2 = (r + (1-4x))/2, so the condition is
# r^2 < 2*(r + 1-4x) and Re(s) > 0.
function interior_fast(x::Float64, y::Float64) :: Bool
    dx = x + 1.0
    if dx * dx + y * y < 0.0624
        return true
    end
    a = 1.0 - 4.0 * x
    b = -4.0 * y
    r = hypot(a, b)
    # Require a clear margin away from the boundary.
    if r + a > 1e-9 && r * r < 2.0 * r + 2.0 * a - 1e-9
        return true
    end
    return false
end

function escape_count(x::Float64, y::Float64) :: Int32
    # Returns 0 for land (no escape in 1..1000), else the escape step.
    if interior_fast(x, y)
        return Int32(0)
    end
    re = 0.0
    im = 0.0
    for step in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return Int32(step)
        end
        re = new_re
        im = new_im
    end
    return Int32(0)
end

# land_top[i*W + j + 1] for rows i = 0..10240, cols j = 0..W-1.
# Returns total water sum over the full (mirrored) picture.
function compute_land!(land::Vector{UInt8}) :: Int64
    water_per_thread = zeros(Int64, 4)
    # Split the half-rows into 4 contiguous blocks.
    block_start = Vector{Int}(undef, 4)
    block_end = Vector{Int}(undef, 4)
    for t in 1:4
        block_start[t] = div((t - 1) * HALF_ROWS, 4) + 1  # 1-based row index
        block_end[t] = div(t * HALF_ROWS, 4)             # inclusive
    end
    Threads.@threads for t in 1:4
        local_sum = Int64(0)
        for ri in block_start[t]:block_end[t]
            i = ri - 1  # row number 0..10240
            y = (10240 - i) / 8192.0
            base = (ri - 1) * W
            for j in 0:(W - 1)
                x = -2.0 + j / 8192.0
                k = escape_count(x, y)
                if k == 0
                    land[base + j + 1] = UInt8(1)
                else
                    land[base + j + 1] = UInt8(0)
                    local_sum += Int64(k)
                    if i != 10240
                        local_sum += Int64(k)  # mirrored row
                    end
                end
            end
        end
        water_per_thread[t] = local_sum
    end
    return sum(water_per_thread)
end

function land_at(land::Vector{UInt8}, i::Int, j::Int) :: Bool
    ii = i <= 10240 ? i : 20480 - i
    return land[ii * W + j + 1] == UInt8(1)
end

function find_root(parent::Vector{Int32}, a::Int32) :: Int32
    while parent[a] != a
        parent[a] = parent[parent[a]]
        a = parent[a]
    end
    return a
end

function main()
    land = zeros(UInt8, HALF_ROWS * W)
    water_total = compute_land!(land)

    # Single scan, row-major, with union-find over provisional labels.
    parent = Vector{Int32}()
    comp_size = Vector{Int64}()
    comp_left = Vector{Int}()
    comp_right = Vector{Int}()
    comp_top = Vector{Int}()
    comp_bottom = Vector{Int}()
    prev_labels = zeros(Int32, W)
    cur_labels = zeros(Int32, W)
    land_count = Int64(0)

    for i in 0:(H - 1)
        for j in 0:(W - 1)
            if !land_at(land, i, j)
                cur_labels[j + 1] = Int32(0)
                continue
            end
            land_count += 1
            left_lab = j > 0 ? cur_labels[j] : Int32(0)   # cur_labels[j] is column j-1
            up_lab = i > 0 ? prev_labels[j + 1] : Int32(0)
            if left_lab != 0 && up_lab != 0
                ra = find_root(parent, left_lab)
                rb = find_root(parent, up_lab)
                if ra == rb
                    root = ra
                    comp_size[root] += 1
                    if j < comp_left[root]; comp_left[root] = j; end
                    if j > comp_right[root]; comp_right[root] = j; end
                    if i < comp_top[root]; comp_top[root] = i; end
                    if i > comp_bottom[root]; comp_bottom[root] = i; end
                else
                    # Merge rb into ra (keep ra as root).
                    parent[rb] = ra
                    comp_size[ra] += comp_size[rb] + 1
                    if comp_left[rb] < comp_left[ra]; comp_left[ra] = comp_left[rb]; end
                    if comp_right[rb] > comp_right[ra]; comp_right[ra] = comp_right[rb]; end
                    if comp_top[rb] < comp_top[ra]; comp_top[ra] = comp_top[rb]; end
                    if comp_bottom[rb] > comp_bottom[ra]; comp_bottom[ra] = comp_bottom[rb]; end
                    if j < comp_left[ra]; comp_left[ra] = j; end
                    if j > comp_right[ra]; comp_right[ra] = j; end
                    if i < comp_top[ra]; comp_top[ra] = i; end
                    if i > comp_bottom[ra]; comp_bottom[ra] = i; end
                end
                cur_labels[j + 1] = ra
            elseif left_lab != 0
                root = find_root(parent, left_lab)
                comp_size[root] += 1
                if j < comp_left[root]; comp_left[root] = j; end
                if j > comp_right[root]; comp_right[root] = j; end
                if i < comp_top[root]; comp_top[root] = i; end
                if i > comp_bottom[root]; comp_bottom[root] = i; end
                cur_labels[j + 1] = root
            elseif up_lab != 0
                root = find_root(parent, up_lab)
                comp_size[root] += 1
                if j < comp_left[root]; comp_left[root] = j; end
                if j > comp_right[root]; comp_right[root] = j; end
                if i < comp_top[root]; comp_top[root] = i; end
                if i > comp_bottom[root]; comp_bottom[root] = i; end
                cur_labels[j + 1] = root
            else
                push!(parent, Int32(length(parent) + 1))
                push!(comp_size, Int64(1))
                push!(comp_left, j)
                push!(comp_right, j)
                push!(comp_top, i)
                push!(comp_bottom, i)
                cur_labels[j + 1] = Int32(length(parent))
            end
        end
        prev_labels, cur_labels = cur_labels, prev_labels
    end

    # Collect roots.
    results = Tuple{Int64, Int, Int, Int, Int}[]
    single_count = 0
    for lab in 1:length(parent)
        if parent[lab] == lab
            push!(results, (comp_size[lab], comp_left[lab], comp_right[lab], comp_top[lab], comp_bottom[lab]))
            if comp_size[lab] == 1
                single_count += 1
            end
        end
    end
    # Sort: size desc, then top asc, then left asc.
    sort!(results, by = r -> (-r[1], r[4], r[2]))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, length(results))
            r = results[k]
            println(io, "$(r[1]),$(r[2]),$(r[3]),$(r[4]),$(r[5])")
        end
    end

    open("results.json", "w") do io
        println(io, "{\"land\": $(land_count), \"islands\": $(length(results)), \"single\": $(single_count), \"total\": $(water_total)}")
    end
end

main()
