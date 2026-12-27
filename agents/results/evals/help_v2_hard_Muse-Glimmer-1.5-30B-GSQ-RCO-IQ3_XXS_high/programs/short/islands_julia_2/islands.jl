# Mandelbrot islands: 20480 columns x 20481 rows.
# Only the upper half (rows 0..10240) is iterated; the lower half is
# the mirror image (y -> -y), so escape counts and land are identical
# there.  Land storage is indexed land[j+1, i+1] (column first,
# row second), which is contiguous in j for a fixed row.

const W = 20480
const H = 20481
const CENTER = 10240
const HALF = CENTER + 1          # rows 0..10240
const STEP = 1.0 / 8192.0
const MAXIT = 1000

# Escape count: 0 means land (no escape in steps 1..1000), otherwise
# the first step with |z| > 2.
@inline function escape_count(x::Float64, y::Float64)::Int
    # Step 1 is z = c.
    if x * x + y * y > 4.0
        return 1
    end
    # Main cardioid, safely inside: the attracting fixed point exists
    # iff r^2 < 2r + 2u for w = 1 - 4c = u + iv, r = |w|.
    # The 1e-9 margin makes the floating-point test conservative:
    # points near the boundary fall through to the iteration.
    if -0.75 <= x <= 0.25
        u = 1.0 - 4.0 * x
        v = -4.0 * y
        r = sqrt(u * u + v * v)
        if r * r + 1e-9 < 2.0 * r + 2.0 * u
            return 0
        end
    end
    # Period-2 bulb: the disk (x+1)^2 + y^2 < 1/16, safely inside.
    if -1.25 <= x <= -0.75
        if (x + 1.0) * (x + 1.0) + y * y < 0.0625 - 1e-10
            return 0
        end
    end
    re = 0.0
    im = 0.0
    for k in 1:MAXIT
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        re = new_re
        im = new_im
        if re * re + im * im > 4.0
            return k
        end
    end
    return 0
end

# Compute one upper-half row (0-based i). Returns the sum of escape
# counts of water points in the row.
function compute_row!(i::Int, land::Array{UInt8,2})::Int64
    y = (CENTER - i) * STEP
    total = Int64(0)
    @inbounds for j in 0:(W - 1)
        x = -2.0 + j * STEP
        e = escape_count(x, y)
        if e == 0
            land[j + 1, i + 1] = 0x01
        else
            land[j + 1, i + 1] = 0x00
            total += e
        end
    end
    return total
end

# Worker grabbing rows dynamically (rows near the real axis are much
# more expensive than rows near the top/bottom).
function worker(tid::Int, next_row::Threads.Atomic{Int64},
               land::Array{UInt8,2}, totals::Vector{Int64},
               axis_sum::Vector{Int64})
    acc = Int64(0)
    while true
        i = Threads.atomic_add!(next_row, Int64(1))
        if i >= HALF
            break
        end
        s = compute_row!(Int(i), land)
        if i == CENTER
            axis_sum[1] = s
        end
        acc += s
    end
    totals[tid] = acc
end

@inline function find_root(parent::Vector{Int32}, x::Int32)::Int32
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

# Streaming two-row labelling over the full grid. The lower half is
# read as the mirror of the stored upper half. Only the previous and
# current rows of labels are kept; union-find holds the component
# statistics (size, left, right, top, bottom) per root.
function label_stream(land::Array{UInt8,2})
    parent = Int32[]
    sz = Int32[]
    left = Int32[]
    right = Int32[]
    top = Int32[]
    bottom = Int32[]
    prev = Vector{Int32}(undef, W)
    curr = Vector{Int32}(undef, W)
    fill!(prev, Int32(0))
    landcount = Int64(0)
    for i in 0:(H - 1)
        src = i <= CENTER ? i : 2 * CENTER - i
        @inbounds for j in 0:(W - 1)
            idx = j + 1
            if land[idx, src + 1] == 0x00
                curr[idx] = Int32(0)
                continue
            end
            landcount += 1
            la = j > 0 ? curr[j] : Int32(0)
            ua = prev[idx]
            if la == 0 && ua == 0
                nid = length(parent) + 1
                push!(parent, Int32(nid))
                push!(sz, Int32(1))
                push!(left, Int32(j))
                push!(right, Int32(j))
                push!(top, Int32(i))
                push!(bottom, Int32(i))
                curr[idx] = Int32(nid)
            elseif la != 0 && ua == 0
                r = find_root(parent, la)
                sz[r] += 1
                if j < left[r]; left[r] = Int32(j); end
                if j > right[r]; right[r] = Int32(j); end
                bottom[r] = Int32(i)
                curr[idx] = r
            elseif la == 0 && ua != 0
                r = find_root(parent, ua)
                sz[r] += 1
                if j < left[r]; left[r] = Int32(j); end
                if j > right[r]; right[r] = Int32(j); end
                bottom[r] = Int32(i)
                curr[idx] = r
            else
                ra = find_root(parent, la)
                rb = find_root(parent, ua)
                if ra == rb
                    sz[ra] += 1
                    if j < left[ra]; left[ra] = Int32(j); end
                    if j > right[ra]; right[ra] = Int32(j); end
                    bottom[ra] = Int32(i)
                    curr[idx] = ra
                elseif sz[ra] >= sz[rb]
                    sz[ra] += sz[rb]
                    if left[rb] < left[ra]; left[ra] = left[rb]; end
                    if right[rb] > right[ra]; right[ra] = right[rb]; end
                    if top[rb] < top[ra]; top[ra] = top[rb]; end
                    if bottom[rb] > bottom[ra]; bottom[ra] = bottom[rb]; end
                    parent[rb] = ra
                    sz[ra] += 1
                    if j < left[ra]; left[ra] = Int32(j); end
                    if j > right[ra]; right[ra] = Int32(j); end
                    bottom[ra] = Int32(i)
                    curr[idx] = ra
                else
                    sz[rb] += sz[ra]
                    if left[ra] < left[rb]; left[rb] = left[ra]; end
                    if right[ra] > right[rb]; right[rb] = right[ra]; end
                    if top[ra] < top[rb]; top[rb] = top[ra]; end
                    if bottom[ra] > bottom[rb]; bottom[rb] = bottom[ra]; end
                    parent[ra] = rb
                    sz[rb] += 1
                    if j < left[rb]; left[rb] = Int32(j); end
                    if j > right[rb]; right[rb] = Int32(j); end
                    bottom[rb] = Int32(i)
                    curr[idx] = rb
                end
            end
        end
        prev, curr = curr, prev
    end
    roots = Tuple{Int32,Int32,Int32,Int32,Int32}[]
    for id in 1:length(parent)
        if parent[id] == id
            push!(roots, (sz[id], left[id], right[id], top[id], bottom[id]))
        end
    end
    return landcount, roots
end

function main()
    land = Array{UInt8,2}(undef, W, HALF)
    # Warm up compilation (row 0 is recomputed by a worker below).
    compute_row!(0, land)
    nthreads = Threads.nthreads()
    next_row = Threads.Atomic{Int64}(0)
    totals = Vector{Int64}(undef, nthreads)
    axis_sum = Vector{Int64}(undef, 1)
    # Compile worker before spawning tasks.
    dummy_next = Threads.Atomic{Int64}(Int64(HALF))
    dummy_totals = Vector{Int64}(undef, 1)
    dummy_axis = Vector{Int64}(undef, 1)
    worker(1, dummy_next, land, dummy_totals, dummy_axis)
    tasks = Task[]
    for tid in 1:nthreads
        push!(tasks, Threads.@spawn worker(tid, next_row, land, totals, axis_sum))
    end
    for t in tasks
        wait(t)
    end
    total_upper = sum(totals)
    total = 2 * total_upper - axis_sum[1]

    landcount, roots = label_stream(land)
    sort!(roots, by = r -> (-r[1], r[4], r[2], r[3], r[5]))
    single = count(r -> r[1] == 1, roots)

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        n = min(200, length(roots))
        for k in 1:n
            r = roots[k]
            println(io, "$(r[1]),$(r[2]),$(r[3]),$(r[4]),$(r[5])")
        end
    end
    open("results.json", "w") do io
        println(io, "{\"land\": $landcount, \"islands\": $(length(roots)), \"single\": $single, \"total\": $total}")
    end
end

main()
