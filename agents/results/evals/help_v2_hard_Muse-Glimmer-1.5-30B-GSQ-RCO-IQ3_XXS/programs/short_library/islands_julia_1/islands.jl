const NCOLS = 20480
const NROWS_HALF = 10241  # rows i = 0..10240 (y >= 0)
const MAXITER = 1000

# Escape count for one point; 0 means land (no escape in steps 1..1000).
function escape_count(x::Float64, y::Float64)::Int32
    # Interior shortcuts, shrunk by 1e-9 so floating rounding cannot
    # promote a point just outside the region to land. Points near the
    # boundary fall through to the full iteration below.
    q = (x - 0.25) * (x - 0.25) + y * y
    if q * (q + (x - 0.25)) < 0.25 * y * y * (1.0 - 1e-9)
        return Int32(0)
    end
    if (x + 1.0) * (x + 1.0) + y * y < 0.0625 * (1.0 - 1e-9)
        return Int32(0)
    end
    re = 0.0
    im = 0.0
    for k in 1:MAXITER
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

function compute_row!(mask::Array{UInt8,2}, row_julia::Int, row_land::Vector{Int64}, row_water::Vector{Int64})
    i0 = row_julia - 1  # 0-based row
    y = (10240 - i0) / 8192.0
    land = Int64(0)
    water_sum = Int64(0)
    @inbounds for j0 in 0:NCOLS-1
        x = -2.0 + j0 / 8192.0
        c = escape_count(x, y)
        if c == 0
            mask[j0 + 1, row_julia] = 0x01
            land += 1
        else
            mask[j0 + 1, row_julia] = 0x00
            water_sum += Int64(c)
        end
    end
    row_land[row_julia] = land
    row_water[row_julia] = water_sum
end

function find_root(parent::Vector{Int32}, a::Int32)::Int32
    r = a
    while parent[r] != r
        r = parent[r]
    end
    while parent[a] != r
        nxt = parent[a]
        parent[a] = r
        a = nxt
    end
    return r
end

function union_roots!(parent::Vector{Int32}, a::Int32, b::Int32)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra != rb
        parent[rb] = ra
    end
end

function main()
    mask = Array{UInt8}(undef, NCOLS, NROWS_HALF)
    row_land = Vector{Int64}(undef, NROWS_HALF)
    row_water = Vector{Int64}(undef, NROWS_HALF)

    Threads.@threads for r in 1:NROWS_HALF
        compute_row!(mask, r, row_land, row_water)
    end

    half_land = sum(row_land)
    half_water = sum(row_water)
    real_land = row_land[NROWS_HALF]
    real_water = row_water[NROWS_HALF]
    total_land = 2 * half_land - real_land
    total_water = 2 * half_water - real_water

    # Run-length union-find over all 20481 rows.
    # mask row for full row i0 (0-based) is i0 if i0 <= 10240 else 20480 - i0.
    parent = Vector{Int32}()
    all_left = Vector{Int32}()
    all_right = Vector{Int32}()
    all_row = Vector{Int32}()
    all_id = Vector{Int32}()

    prev_left = Vector{Int32}()
    prev_right = Vector{Int32}()
    prev_id = Vector{Int32}()

    for i0 in 0:20480
        src = i0 <= 10240 ? i0 : 20480 - i0
        cur_left = Vector{Int32}()
        cur_right = Vector{Int32}()
        cur_id = Vector{Int32}()

        j0 = 0
        @inbounds while j0 < NCOLS
            if mask[j0 + 1, src + 1] == 0x01
                l = j0
                while j0 < NCOLS && mask[j0 + 1, src + 1] == 0x01
                    j0 += 1
                end
                r = j0 - 1
                push!(parent, Int32(length(parent) + 1))
                id = Int32(length(parent))
                push!(cur_left, Int32(l))
                push!(cur_right, Int32(r))
                push!(cur_id, id)
                push!(all_left, Int32(l))
                push!(all_right, Int32(r))
                push!(all_row, Int32(i0))
                push!(all_id, id)
            else
                j0 += 1
            end
        end

        # Union each current run with overlapping previous-row runs.
        p = 1
        np = length(prev_left)
        for idx in 1:length(cur_left)
            l = cur_left[idx]
            r = cur_right[idx]
            while p <= np && prev_right[p] < l
                p += 1
            end
            q = p
            while q <= np && prev_left[q] <= r
                union_roots!(parent, cur_id[idx], prev_id[q])
                q += 1
            end
        end

        prev_left = cur_left
        prev_right = cur_right
        prev_id = cur_id
    end

    nlabels = length(parent)
    sizes = zeros(Int64, nlabels)
    lefts = fill(Int32(typemax(Int32)), nlabels)
    rights = fill(Int32(-1), nlabels)
    tops = fill(Int32(typemax(Int32)), nlabels)
    bottoms = fill(Int32(-1), nlabels)
    seen = falses(nlabels)

    for k in 1:length(all_id)
        root = find_root(parent, all_id[k])
        seen[root] = true
        sizes[root] += Int64(all_right[k] - all_left[k] + 1)
        if all_left[k] < lefts[root]
            lefts[root] = all_left[k]
        end
        if all_right[k] > rights[root]
            rights[root] = all_right[k]
        end
        if all_row[k] < tops[root]
            tops[root] = all_row[k]
        end
        if all_row[k] > bottoms[root]
            bottoms[root] = all_row[k]
        end
    end

    islands_vec = Tuple{Int64,Int32,Int32,Int32,Int32}[]
    single = 0
    for root in 1:nlabels
        if seen[root]
            if sizes[root] == 1
                single += 1
            end
            push!(islands_vec, (sizes[root], lefts[root], rights[root], tops[root], bottoms[root]))
        end
    end
    n_islands = length(islands_vec)

    sort!(islands_vec, by = x -> (-x[1], x[4], x[2], x[3], x[5]))
    top_n = min(200, length(islands_vec))

    open("islands.csv", "w") do io
        write(io, "size,left,right,top,bottom\n")
        for k in 1:top_n
            sz, l, r, t, b = islands_vec[k]
            write(io, "$sz,$l,$r,$t,$b\n")
        end
    end

    open("results.json", "w") do io
        write(io, "{\"land\": $total_land, \"islands\": $n_islands, \"single\": $single, \"total\": $total_water}\n")
    end
end

main()
