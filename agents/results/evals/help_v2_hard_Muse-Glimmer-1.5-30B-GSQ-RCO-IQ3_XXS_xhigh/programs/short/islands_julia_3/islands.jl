const NCOL = 20480
const NROW = 20481
const HALF_ROWS = 10241  # rows i = 0 .. 10240 (y >= 0)
const WORDS_PER_ROW = NCOL ÷ 64  # 320

# Escape count: 0 means land (no escape in steps 1..1000),
# otherwise the first step with |z| > 2, computed exactly as specified.
@inline function escape_count(x::Float64, y::Float64)::Int32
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

# Exact integer test for the main cardioid.
# X = 8192*x, Y = 8192*y.  The cardioid is the set of c for which
# c = z - z^2 for some z with |z| < 1/2 (attracting fixed point).
# With e = x - 1/4 and q = e^2 + y^2, this is equivalent to
# 2q + e < sqrt(q).  Writing E = 8192*e and S = E^2 + Y^2,
# L = 2S + 8192*E, the inequality becomes L < 8192*sqrt(S),
# which is tested exactly in integers.
@inline function in_cardioid(X::Int32, Y::Int32)::Bool
    E = Int64(X) - 2048
    S = E * E + Int64(Y) * Int64(Y)
    L = 2 * S + 8192 * E
    if L < 0
        return true
    end
    return L * L < Int64(67108864) * S
end

# Exact integer test for the period-2 bulb: the disc |c + 1| < 1/4.
# X = 8192*x, Y = 8192*y.
@inline function in_period2(X::Int32, Y::Int32)::Bool
    if X < -12288 || X > -6144 || Y > 2048 || Y < -2048
        return false
    end
    dx = Int64(X) + 8192
    return dx * dx + Int64(Y) * Int64(Y) < Int64(4194304)
end

# Compute one row (1-based r, row i = r-1, y >= 0) into the bit array.
# Words are stored row by row; bit k of a word is column k mod 64.
function compute_row!(words::Vector{UInt64}, row_water::Vector{Int64},
                     row_land::Vector{Int64}, r::Int)
    i = r - 1
    Y = Int32(10240 - i)
    y = Float64(Y) / 8192.0
    word_base = (r - 1) * WORDS_PER_ROW  # 0-based word index
    mask = UInt64(0)
    water_sum = Int64(0)
    land_cnt = Int64(0)
    for j in 0:(NCOL - 1)
        X = Int32(j - 16384)
        x = Float64(X) / 8192.0
        if in_cardioid(X, Y) || in_period2(X, Y)
            land_cnt += 1
            mask |= UInt64(1) << (j & 63)
        else
            cnt = escape_count(x, y)
            if cnt == 0
                land_cnt += 1
                mask |= UInt64(1) << (j & 63)
            else
                water_sum += Int64(cnt)
            end
        end
        if (j & 63) == 63
            words[word_base + (j ÷ 64) + 1] = mask
            mask = UInt64(0)
        end
    end
    row_water[r] = water_sum
    row_land[r] = land_cnt
end

@inline function find_root(parent::Vector{Int32}, x::Int)::Int
    root = x
    while parent[root] != root
        root = parent[root]
    end
    while parent[x] != root
        nxt = parent[x]
        parent[x] = root
        x = nxt
    end
    return root
end

function union_labels!(parent::Vector{Int32}, sz::Vector{Int32},
                      bl::Vector{Int32}, br::Vector{Int32},
                      bt::Vector{Int32}, bb::Vector{Int32},
                      a::Int, b::Int)::Int
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra == rb
        return ra
    end
    if sz[ra] < sz[rb]
        ra, rb = rb, ra
    end
    parent[rb] = ra
    sz[ra] += sz[rb]
    if bl[rb] < bl[ra]
        bl[ra] = bl[rb]
    end
    if br[rb] > br[ra]
        br[ra] = br[rb]
    end
    if bt[rb] < bt[ra]
        bt[ra] = bt[rb]
    end
    if bb[rb] > bb[ra]
        bb[ra] = bb[rb]
    end
    return ra
end

function ensure_capacity!(parent::Vector{Int32}, sz::Vector{Int32},
                         bl::Vector{Int32}, br::Vector{Int32},
                         bt::Vector{Int32}, bb::Vector{Int32}, need::Int)
    if need > length(parent)
        newcap = length(parent) * 2
        while newcap < need
            newcap *= 2
        end
        resize!(parent, newcap)
        resize!(sz, newcap)
        resize!(bl, newcap)
        resize!(br, newcap)
        resize!(bt, newcap)
        resize!(bb, newcap)
    end
end

# Scan all rows (using symmetry for i > 10240) and label islands
# with a union-find over land runs. Returns a vector of
# (size, top, left, right, bottom) for every island.
function label_islands(words::Vector{UInt64})
    parent = Vector{Int32}(undef, 1_000_000)
    sz = Vector{Int32}(undef, 1_000_000)
    bl = Vector{Int32}(undef, 1_000_000)
    br = Vector{Int32}(undef, 1_000_000)
    bt = Vector{Int32}(undef, 1_000_000)
    bb = Vector{Int32}(undef, 1_000_000)
    label_count = 0
    prev_labels = zeros(Int32, NCOL)
    cur_labels = zeros(Int32, NCOL)

    for i in 0:(NROW - 1)
        top_row = i <= 10240 ? i : (20480 - i)
        word_base = top_row * WORDS_PER_ROW
        cur_run = 0
        for block in 0:(WORDS_PER_ROW - 1)
            word = words[word_base + block + 1]
            base_j = block * 64
            for k in 0:63
                j = base_j + k
                if ((word >> k) & UInt64(1)) != 0
                    above = prev_labels[j + 1]
                    if cur_run != 0
                        root = find_root(parent, cur_run)
                        sz[root] += 1
                        if j > br[root]
                            br[root] = Int32(j)
                        end
                        bb[root] = Int32(i)
                        if above != 0
                            union_labels!(parent, sz, bl, br, bt, bb, cur_run, Int(above))
                        end
                        cur_labels[j + 1] = cur_run
                    else
                        label_count += 1
                        ensure_capacity!(parent, sz, bl, br, bt, bb, Int(label_count))
                        parent[label_count] = Int32(label_count)
                        sz[label_count] = Int32(1)
                        bl[label_count] = Int32(j)
                        br[label_count] = Int32(j)
                        bt[label_count] = Int32(i)
                        bb[label_count] = Int32(i)
                        cur_run = label_count
                        if above != 0
                            union_labels!(parent, sz, bl, br, bt, bb, cur_run, Int(above))
                        end
                        cur_labels[j + 1] = cur_run
                    end
                else
                    cur_run = 0
                    cur_labels[j + 1] = 0
                end
            end
        end
        prev_labels, cur_labels = cur_labels, prev_labels
    end

    islands = Tuple{Int32,Int32,Int32,Int32,Int32}[]
    for id in 1:label_count
        if parent[id] == id
            push!(islands, (sz[id], bt[id], bl[id], br[id], bb[id]))
        end
    end
    return islands
end

function island_less(a::Tuple{Int32,Int32,Int32,Int32,Int32},
                     b::Tuple{Int32,Int32,Int32,Int32,Int32})::Bool
    if a[1] != b[1]
        return a[1] > b[1]  # larger size first
    end
    if a[2] != b[2]
        return a[2] < b[2]  # smaller top first
    end
    if a[3] != b[3]
        return a[3] < b[3]  # smaller left first
    end
    if a[4] != b[4]
        return a[4] < b[4]
    end
    return a[5] < b[5]
end

function main()
    words = Vector{UInt64}(undef, HALF_ROWS * WORDS_PER_ROW)
    row_water = zeros(Int64, HALF_ROWS)
    row_land = zeros(Int64, HALF_ROWS)

    Threads.@threads for r in 1:HALF_ROWS
        compute_row!(words, row_water, row_land, r)
    end

    islands = label_islands(words)

    land = Int64(0)
    single = Int64(0)
    for isl in islands
        land += Int64(isl[1])
        if isl[1] == 1
            single += 1
        end
    end
    total = Int64(2) * sum(row_water[1:(HALF_ROWS - 1)]) + row_water[HALF_ROWS]

    sort!(islands, lt=island_less)
    nwrite = min(200, length(islands))
    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for t in 1:nwrite
            isl = islands[t]
            # isl = (size, top, left, right, bottom)
            println(io, "$(isl[1]),$(isl[3]),$(isl[4]),$(isl[2]),$(isl[5])")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"land\": $(land), \"islands\": $(length(islands)), \"single\": $(single), \"total\": $(total)}")
    end
end

main()
