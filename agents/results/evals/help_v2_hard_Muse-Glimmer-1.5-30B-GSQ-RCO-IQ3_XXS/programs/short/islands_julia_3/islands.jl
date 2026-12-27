const NC = 20480
const NR = 20481
const HALF_ROWS = 10241  # rows 0..10240

# Returns -1 for land, otherwise the first escape step (1..1000).
# The analytic tests below are sufficient conditions for being in the
# Mandelbrot set (attracting fixed point / period-2 cycle); if they
# fail, the exact iteration decides.  This never changes the result.
function escape_count(x::Float64, y::Float64)::Int32
    # Main cardioid: |s|^2 < 2*|Re s| with s^2 = 1-4c, i.e.
    # A^2 < 2*A + 2*(1-4x) where A = |1-4c|.
    dx = 1.0 - 4.0 * x
    A = sqrt(dx * dx + 16.0 * y * y)
    if A * A < 2.0 * A + 2.0 * dx
        return Int32(-1)
    end
    # Period-2 bulb: disk centred at -1 with radius 1/4.
    if (x + 1.0) * (x + 1.0) + y * y < 0.0625
        return Int32(-1)
    end
    re = 0.0
    im = 0.0
    for step in 1:1000
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        re = new_re
        im = new_im
        if re * re + im * im > 4.0
            return Int32(step)
        end
    end
    return Int32(-1)
end

function find_root(parent::Vector{Int32}, x::Int32)::Int32
    r = x
    while parent[r] != r
        r = parent[r]
    end
    # path compression
    while parent[x] != r
        nxt = parent[x]
        parent[x] = r
        x = nxt
    end
    return r
end

# Union by size; updates the aggregate data of the new root.
# Returns the new root.
function union_roots(parent::Vector{Int32}, csize::Vector{Int32},
                     cl::Vector{Int32}, cr::Vector{Int32},
                     ct::Vector{Int32}, cb::Vector{Int32},
                     a::Int32, b::Int32)::Int32
    if a == b
        return a
    end
    if csize[a] < csize[b]
        a, b = b, a
    end
    parent[b] = a
    csize[a] += csize[b]
    if cl[b] < cl[a]; cl[a] = cl[b]; end
    if cr[b] > cr[a]; cr[a] = cr[b]; end
    if ct[b] < ct[a]; ct[a] = ct[b]; end
    if cb[b] > cb[a]; cb[a] = cb[b]; end
    return a
end

# land[j, i] (1-based storage: j = column+1, i = row+1).
# Returns a vector of (size, left, right, top, bottom) for every island,
# in 0-based column/row coordinates.
function scan_islands(land::Array{UInt8,2})
    parent = Vector{Int32}()
    csize = Vector{Int32}()
    cl = Vector{Int32}()
    cr = Vector{Int32}()
    ct = Vector{Int32}()
    cb = Vector{Int32}()
    prev = Vector{Int32}(undef, NC)
    cur = Vector{Int32}(undef, NC)
    fill!(prev, Int32(0))

    for i in 0:(NR - 1)
        row = i + 1
        for j in 0:(NC - 1)
            col = j + 1
            if land[col, row] == UInt8(0)
                cur[col] = Int32(0)
                continue
            end
            label = Int32(0)
            if i > 0 && prev[col] != Int32(0)
                label = find_root(parent, prev[col])
            end
            if j > 0 && cur[col - 1] != Int32(0)
                l2 = find_root(parent, cur[col - 1])
                if label == Int32(0)
                    label = l2
                elseif l2 != label
                    label = union_roots(parent, csize, cl, cr, ct, cb, label, l2)
                end
            end
            if label == Int32(0)
                id = Int32(length(parent) + 1)
                push!(parent, id)
                push!(csize, Int32(1))
                push!(cl, Int32(j))
                push!(cr, Int32(j))
                push!(ct, Int32(i))
                push!(cb, Int32(i))
                label = id
            else
                csize[label] += Int32(1)
                if j < cl[label]; cl[label] = Int32(j); end
                if j > cr[label]; cr[label] = Int32(j); end
                if i < ct[label]; ct[label] = Int32(i); end
                if i > cb[label]; cb[label] = Int32(i); end
            end
            cur[col] = label
        end
        # swap prev and cur for the next row
        prev, cur = cur, prev
        fill!(cur, Int32(0))
    end

    islands = Tuple{Int32,Int32,Int32,Int32,Int32}[]
    for id in 1:length(parent)
        if parent[id] == id
            push!(islands, (csize[id], cl[id], cr[id], ct[id], cb[id]))
        end
    end
    return islands
end

function main()
    # Storage: first index = column (0-based + 1), second = row (0-based + 1).
    land = Array{UInt8}(undef, NC, NR)

    land_thread = zeros(Int64, 64)
    water_thread = zeros(Int64, 64)

    Base.Threads.@threads for i in 0:(HALF_ROWS - 1)
        y = (10240.0 - i) / 8192.0
        lc = Int64(0)
        wc = Int64(0)
        row = i + 1
        for j in 0:(NC - 1)
            x = -2.0 + j / 8192.0
            c = escape_count(x, y)
            if c < 0
                land[j + 1, row] = UInt8(1)
                lc += 1
            else
                land[j + 1, row] = UInt8(0)
                wc += c
            end
        end
        tid = Base.Threads.threadid()
        land_thread[tid] += lc
        water_thread[tid] += wc
    end

    # Real-axis row (i = 10240) computed separately, for the doubling below.
    land_real = Int64(0)
    water_real = Int64(0)
    for j in 0:(NC - 1)
        x = -2.0 + j / 8192.0
        c = escape_count(x, 0.0)
        if c < 0
            land_real += 1
        else
            water_real += c
        end
    end

    land_half = sum(land_thread)
    water_half = sum(water_thread)

    # Mirror rows 0..10239 into rows 10241..20480 (conjugate symmetry).
    for i in HALF_ROWS:(NR - 1)
        src = NR - i  # 1-based source row: (20480 - i) + 1 = 20481 - i
        dst = i + 1
        for j in 1:NC
            land[j, dst] = land[j, src]
        end
    end

    land_total = 2 * land_half - land_real
    water_total = 2 * water_half - water_real

    islands = scan_islands(land)
    n_islands = length(islands)
    n_single = count(t -> t[1] == 1, islands)

    sort!(islands, by = t -> (-t[1], t[4], t[2]))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        for k in 1:min(200, n_islands)
            s, l, r, t, b = islands[k]
            println(io, "$s,$l,$r,$t,$b")
        end
    end

    open("results.json", "w") do io
        println(io, "{\"land\": $land_total, \"islands\": $n_islands, \"single\": $n_single, \"total\": $water_total}")
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
