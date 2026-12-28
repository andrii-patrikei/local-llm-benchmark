using Printf

const NCOLS = 20480
const NROWS = 20481
const HALF_ROWS = 10241  # rows 0..10240
const WORDS_PER_ROW = NCOLS ÷ 64
const MAXITER = 1000

# Escape count for one point. Returns 0 if land (no escape in 1..1000),
# otherwise the first step with |z| > 2.
function escape_count(x::Float64, y::Float64)
    re = 0.0
    im = 0.0
    @inbounds for step in 1:MAXITER
        new_re = re * re - im * im + x
        new_im = 2.0 * re * im + y
        if new_re * new_re + new_im * new_im > 4.0
            return step
        end
        re = new_re
        im = new_im
    end
    return 0
end

# Analytic interior tests (with a safety margin, so floating rounding
# can never turn an exterior point into land). If they fail, fall back
# to iteration.
function is_interior_analytic(x::Float64, y::Float64)
    # Main cardioid
    dx = x - 0.25
    q = dx * dx + y * y
    if q * (q + dx) < 0.25 * y * y - 1.0e-12
        return true
    end
    # Period-2 bulb: centre -1, radius 1/4
    dx2 = x + 1.0
    if dx2 * dx2 + y * y < 0.0625 - 1.0e-12
        return true
    end
    return false
end

# Compute one row (half-grid rows 0..10240) into packed bits.
# Returns (land_count, water_sum).
function compute_row!(packed::Vector{UInt64}, row::Int, xs::Vector{Float64}, y::Float64)
    base = row * WORDS_PER_ROW
    land = 0
    water_sum = 0
    @inbounds for j in 0:(NCOLS - 1)
        x = xs[j + 1]
        cnt = 0
        if !is_interior_analytic(x, y)
            cnt = escape_count(x, y)
        end
        if cnt == 0
            land += 1
            packed[base + (j ÷ 64) + 1] |= UInt64(1) << (j % 64)
        else
            water_sum += cnt
        end
    end
    return land, water_sum
end

function find_root(parent::Vector{Int32}, i::Int32)
    while parent[i] != i
        parent[i] = parent[parent[i]]
        i = parent[i]
    end
    return i
end

function union_runs!(parent::Vector{Int32}, a::Int32, b::Int32)
    ra = find_root(parent, a)
    rb = find_root(parent, b)
    if ra != rb
        parent[rb] = ra
    end
    return nothing
end

function main()
    xs = Array{Float64,1}(undef, NCOLS)
    @inbounds for j in 0:(NCOLS - 1)
        xs[j + 1] = -2.0 + j / 8192.0
    end

    packed = zeros(UInt64, HALF_ROWS * WORDS_PER_ROW)

    nthreads = max(Threads.nthreads(), 16)
    land_per_thread = zeros(Int64, nthreads)
    water_per_thread = zeros(Int64, nthreads)
    middle_land = zeros(Int64, 1)
    middle_water = zeros(Int64, 1)

    Threads.@threads for row in 0:(HALF_ROWS - 1)
        y = (10240 - row) / 8192.0
        land, ws = compute_row!(packed, row, xs, y)
        tid = Threads.threadid()
        land_per_thread[tid] += land
        water_per_thread[tid] += ws
        if row == 10240
            middle_land[1] = land
            middle_water[1] = ws
        end
    end

    land_half = sum(land_per_thread)
    water_half = sum(water_per_thread)
    land_total = 2 * land_half - middle_land[1]
    water_total = 2 * water_half - middle_water[1]

    # Run-length extraction over the full grid, unioning adjacent rows.
    run_start = Int32[]
    run_end = Int32[]
    run_row = Int32[]
    parent = Int32[]

    prev_start = Int32[]
    prev_end = Int32[]
    prev_id = Int32[]

    for row in 0:(NROWS - 1)
        src_row = row <= 10240 ? row : 20480 - row
        base = src_row * WORDS_PER_ROW

        cur_start = Int32[]
        cur_end = Int32[]
        cur_id = Int32[]

        cur_run_start = -1
        @inbounds for w in 0:(WORDS_PER_ROW - 1)
            word = packed[base + w + 1]
            for k in 0:63
                j = w * 64 + k
                bit = (word >> k) & UInt64(1)
                if bit == 1
                    if cur_run_start < 0
                        cur_run_start = Int32(j)
                    end
                else
                    if cur_run_start >= 0
                        push!(cur_start, cur_run_start)
                        push!(cur_end, Int32(j - 1))
                        push!(run_start, cur_run_start)
                        push!(run_end, Int32(j - 1))
                        push!(run_row, Int32(row))
                        id = Int32(length(parent) + 1)
                        push!(parent, id)
                        push!(cur_id, id)
                        cur_run_start = -1
                    end
                end
            end
        end
        if cur_run_start >= 0
            push!(cur_start, cur_run_start)
            push!(cur_end, Int32(NCOLS - 1))
            push!(run_start, cur_run_start)
            push!(run_end, Int32(NCOLS - 1))
            push!(run_row, Int32(row))
            id = Int32(length(parent) + 1)
            push!(parent, id)
            push!(cur_id, id)
        end

        # Union overlapping runs of this row with previous row.
        pi = 1
        @inbounds while pi <= length(prev_start) && length(cur_start) >= 1
            # advance pi while prev run ends before current run starts
            while pi <= length(prev_start) && prev_end[pi] < cur_start[1]
                pi += 1
            end
            # union all prev runs overlapping first current run (handled
            # by outer loop below via two-pointer scan)
            break
        end
        # Simple two-pointer scan:
        p = 1
        c = 1
        @inbounds while p <= length(prev_start) && c <= length(cur_start)
            if prev_end[p] < cur_start[c]
                p += 1
            elseif cur_end[c] < prev_start[p]
                c += 1
            else
                union_runs!(parent, prev_id[p], cur_id[c])
                # advance the run that ends first
                if prev_end[p] <= cur_end[c]
                    p += 1
                else
                    c += 1
                end
            end
        end

        prev_start = cur_start
        prev_end = cur_end
        prev_id = cur_id
    end

    nruns = length(run_start)
    # Map roots to component ids.
    root_to_comp = Dict{Int32, Int32}()
    run_comp = Array{Int32,1}(undef, nruns)
    ncomp = 0
    @inbounds for i in 1:nruns
        r = find_root(parent, Int32(i))
        cid = get(root_to_comp, r, Int32(0))
        if cid == 0
            ncomp += 1
            cid = Int32(ncomp)
            root_to_comp[r] = cid
        end
        run_comp[i] = cid
    end

    comp_size = zeros(Int64, ncomp)
    comp_left = Array{Int32,1}(undef, ncomp)
    comp_right = Array{Int32,1}(undef, ncomp)
    comp_top = Array{Int32,1}(undef, ncomp)
    comp_bottom = Array{Int32,1}(undef, ncomp)
    for i in 1:ncomp
        comp_left[i] = Int32(NCOLS - 1)
        comp_right[i] = Int32(-1)
        comp_top[i] = Int32(NROWS - 1)
        comp_bottom[i] = Int32(-1)
    end
    @inbounds for i in 1:nruns
        cid = run_comp[i]
        comp_size[cid] += Int64(run_end[i] - run_start[i] + 1)
        if run_start[i] < comp_left[cid]; comp_left[cid] = run_start[i]; end
        if run_end[i] > comp_right[cid]; comp_right[cid] = run_end[i]; end
        if run_row[i] < comp_top[cid]; comp_top[cid] = run_row[i]; end
        if run_row[i] > comp_bottom[cid]; comp_bottom[cid] = run_row[i]; end
    end

    single = 0
    @inbounds for i in 1:ncomp
        if comp_size[i] == 1
            single += 1
        end
    end

    # Build list for top-200 sorting.
    comps = Array{NamedTuple,1}(undef, ncomp)
    @inbounds for i in 1:ncomp
        comps[i] = (size = comp_size[i], left = comp_left[i], right = comp_right[i],
                     top = comp_top[i], bottom = comp_bottom[i])
    end
    sort!(comps, by = x -> (-x.size, x.top, x.left))

    open("islands.csv", "w") do io
        println(io, "size,left,right,top,bottom")
        nwrite = min(200, ncomp)
        for i in 1:nwrite
            c = comps[i]
            println(io, "$(c.size),$(c.left),$(c.right),$(c.top),$(c.bottom)")
        end
    end

    # results.json with exact integers
    open("results.json", "w") do io
        write(io, "{\"land\": $(land_total), \"islands\": $(ncomp), \"single\": $(single), \"total\": $(water_total)}")
    end

    println("land=$(land_total) islands=$(ncomp) single=$(single) total=$(water_total)")
    return nothing
end

main()
