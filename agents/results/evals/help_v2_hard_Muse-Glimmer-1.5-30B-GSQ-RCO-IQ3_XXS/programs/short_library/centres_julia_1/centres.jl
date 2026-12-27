using Printf

const NPERIOD = 12
const TARGET_WIDTH = 1.0e-4

# Test the Julia (column-major) order of a 3 x 4 array.
function test_array_order()
    A = zeros(Int, 3, 4)          # A[row, column]
    for j in 1:4                 # outer loop over columns
        for i in 1:3            # inner loop over rows (contiguous in memory)
            A[i, j] = (j - 1) * 3 + i
        end
    end
    @assert A[1, 1] == 1 && A[3, 1] == 3 && A[1, 2] == 4 && A[3, 4] == 12
    seq = Int[]
    for j in 1:4
        for i in 1:3
            push!(seq, A[i, j])
        end
    end
    @assert seq == collect(1:12)
    println("array order test (3x4, column-major) ok")
    return true
end

# Evaluate P(c) = z_N and its derivative, where z_0 = 0, z_{n+1} = z_n^2 + c.
function eval_p(c::ComplexF64, n::Int)
    z = 0.0 + 0.0im
    dz = 0.0 + 0.0im
    for _ in 1:n
        dz = 2.0 * z * dz + 1.0
        z = z * z + c
    end
    return z, dz
end

function eval_p_real(x::Float64, n::Int)
    z = 0.0
    dz = 0.0
    for _ in 1:n
        dz = 2.0 * z * dz + 1.0
        z = z * z + x
    end
    return z, dz
end

# Orbit values z_1, ..., z_n for a given c.
function orbit(c::ComplexF64, n::Int)
    vals = Vector{ComplexF64}(undef, n)
    z = 0.0 + 0.0im
    for k in 1:n
        z = z * z + c
        vals[k] = z
    end
    return vals
end

# Newton iteration for P(c) = 0.
function newton_complex(c::ComplexF64, n::Int)
    x = c
    for _ in 1:100
        p, dp = eval_p(x, n)
        if dp == 0.0
            return false, x
        end
        step = p / dp
        x -= step
        if abs(step) < 5.0e-15
            p2, _ = eval_p(x, n)
            if abs(p2) < 1.0e-9
                return true, x
            end
        end
    end
    p, _ = eval_p(x, n)
    return abs(p) < 1.0e-9, x
end

function newton_real(x::Float64, n::Int)
    for _ in 1:100
        p, dp = eval_p_real(x, n)
        if dp == 0.0
            return false, x
        end
        step = p / dp
        x -= step
        if abs(step) < 5.0e-15
            p2, _ = eval_p_real(x, n)
            if abs(p2) < 1.0e-9
                return true, x
            end
        end
    end
    p, _ = eval_p_real(x, n)
    return abs(p) < 1.0e-9, x
end

# Wrap an angle difference to (-pi, pi].
function wrap_angle(d::Float64)
    return mod(d + pi, 2.0 * pi) - pi
end

# Accumulate the (unwrapped) argument change along a straight segment.
# Returns NaN if P vanishes on the segment.
function segment_delta(a::ComplexF64, b::ComplexF64, pa::ComplexF64, pb::ComplexF64, max_len::Float64)
    if pa == 0.0 || pb == 0.0
        return NaN
    end
    delta = wrap_angle(angle(pb) - angle(pa))
    len = abs(b - a)
    if len <= 1.0e-10
        return delta
    end
    if len <= max_len / 4.0 && abs(delta) <= 0.5
        # Midpoint sanity check: a hidden loop would show up as a deviation.
        m = (a + b) / 2.0
        pm = eval_p(m, NPERIOD)[1]
        if pm == 0.0
            return NaN
        end
        d1 = wrap_angle(angle(pm) - angle(pa))
        d2 = wrap_angle(angle(pb) - angle(pm))
        if abs(d1 - delta / 2.0) > 0.25 || abs(d2 - delta / 2.0) > 0.25
            mval = pm
            return segment_delta(a, m, pa, mval, max_len) + segment_delta(m, b, mval, pb, max_len)
        end
        return delta
    end
    if len <= 1.0e-12
        return delta
    end
    m = (a + b) / 2.0
    pm = eval_p(m, NPERIOD)[1]
    if pm == 0.0
        return NaN
    end
    return segment_delta(a, m, pa, pm, max_len) + segment_delta(m, b, pm, pb, max_len)
end

# Number of roots of P in the rectangle, by the argument principle.
# Returns -1 if the count is unreliable (root on the boundary / bad winding).
function count_roots_in_box(x0::Float64, x1::Float64, y0::Float64, y1::Float64)
    width = x1 - x0
    max_len = width / 8.0
    corners = ComplexF64[x0 + y0 * 1.0im, x1 + y0 * 1.0im, x1 + y1 * 1.0im, x0 + y1 * 1.0im]
    total = 0.0
    for j in 1:4
        a = corners[j]
        b = corners[j == 4 ? 1 : j + 1]
        pa = eval_p(a, NPERIOD)[1]
        pb = eval_p(b, NPERIOD)[1]
        d = segment_delta(a, b, pa, pb, max_len)
        if isnan(d)
            return -1
        end
        total += d
    end
    k = round(total / (2.0 * pi))
    if abs(total / (2.0 * pi) - k) > 0.05
        return -1
    end
    return Int(k)
end

# Try Newton from several starts in the box; accept only a root inside the box.
function try_newton_in_box(x0::Float64, x1::Float64, y0::Float64, y1::Float64)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    w = (x1 - x0) / 4.0
    starts = [cx + cy * 1.0im,
              cx + w + (cy + w) * 1.0im,
              cx - w + (cy + w) * 1.0im,
              cx + w + (cy - w) * 1.0im,
              cx - w + (cy - w) * 1.0im]
    for s in starts
        ok, root = newton_complex(s, NPERIOD)
        if ok && x0 - 1.0e-9 <= real(root) <= x1 + 1.0e-9 &&
           y0 - 1.0e-9 <= imag(root) <= y1 + 1.0e-9
            return true, root
        end
    end
    return false, cx + cy * 1.0im
end

# True if every c in the box has an orbit escaping past radius 2
# (disk propagation over the box). Then z_12 can never be 0.
function box_escapes(x0::Float64, x1::Float64, y0::Float64, y1::Float64)
    cc = (x0 + x1) / 2.0 + ((y0 + y1) / 2.0) * 1.0im
    rc = hypot((x1 - x0) / 2.0, (y1 - y0) / 2.0)
    zc = 0.0 + 0.0im
    r = 0.0
    for _ in 1:NPERIOD
        r = 2.0 * abs(zc) * r + r * r + rc
        zc = zc * zc + cc
        if abs(zc) - r > 2.0
            return true
        end
    end
    return false
end

# Process one box, appending polished roots to `out`.
function process_box(x0::Float64, x1::Float64, y0::Float64, y1::Float64, out::Vector{ComplexF64})
    if box_escapes(x0, x1, y0, y1)
        return
    end
    if x1 - x0 > 0.1
        # Subdivide first: the argument principle on a large exterior box
        # is far too expensive (z_12 is huge and phase-sensitive there).
        xm = (x0 + x1) / 2.0
        ym = (y0 + y1) / 2.0
        for j in 1:2
            for i in 1:2
                process_box(i == 1 ? x0 : xm, i == 1 ? xm : x1,
                            j == 1 ? y0 : ym, j == 1 ? ym : y1, out)
            end
        end
        return
    end
    cnt = count_roots_in_box(x0, x1, y0, y1)
    if cnt == 0
        return
    end
    width = x1 - x0
    if cnt == 1 && width <= TARGET_WIDTH
        ok, root = try_newton_in_box(x0, x1, y0, y1)
        if ok
            push!(out, root)
            return
        elseif width > 1.0e-7
            # Subdivide and retry (fall through to subdivision below).
        else
            println("WARNING: Newton failed in box $x0,$x1,$y0,$y1")
            return
        end
    elseif cnt == -1 && width <= TARGET_WIDTH
        ok, root = try_newton_in_box(x0, x1, y0, y1)
        if ok
            push!(out, root)
        elseif width > 1.0e-7
            # Subdivide and retry.
        else
            println("WARNING: unreliable count and Newton failed in box $x0,$x1,$y0,$y1")
            return
        end
    end
    if width <= 1.0e-7 && cnt != 1
        println("WARNING: giving up on tiny box $x0,$x1,$y0,$y1 count=$cnt")
        return
    end
    # Subdivide into 4 sub-boxes. Loop over columns (j) outer, rows (i) inner,
    # matching Julia's column-major storage of a 2 x 2 grid.
    xm = (x0 + x1) / 2.0
    ym = (y0 + y1) / 2.0
    subx = [(x0, xm), (xm, x1)]  # indexed by column j
    suby = [(y0, ym), (ym, y1)]  # indexed by row i
    for j in 1:2
        for i in 1:2
            process_box(subx[j][1], subx[j][2], suby[i][1], suby[i][2], out)
        end
    end
end

function main()
    test_array_order()

    # Split the search domain into a 4 x 4 grid of top-level boxes and
    # process them in parallel. `grid` is stored as a 4 x 4 array
    # (row, column); loops run over columns first.
    ngrid = 4
    grid = Array{Vector{ComplexF64}, 2}(undef, ngrid, ngrid)
    for j in 1:ngrid
        for i in 1:ngrid
            grid[i, j] = ComplexF64[]
        end
    end

    # Asymmetric domain [-2.11, 2.317]: dyadic subdivision lines avoid
    # the exact roots c = 0 and c = -1 on box boundaries.
    xs = collect(-2.11:4.37 / ngrid:2.317)
    ys = collect(-2.11:4.37 / ngrid:2.317)

    Threads.@threads for j in 1:ngrid
        for i in 1:ngrid
            process_box(xs[i], xs[i + 1], ys[j], ys[j + 1], grid[i, j])
        end
    end

    all_roots = ComplexF64[]
    for j in 1:ngrid
        for i in 1:ngrid
            append!(all_roots, grid[i, j])
        end
    end

    println("total roots of P12 found: $(length(all_roots)) (expected 2048)")
    @assert length(all_roots) == 2048

    # Keep only primitive period-12 centres: z_12 = 0 and z_1..z_11 != 0.
    centres = ComplexF64[]
    min_intermediate = Inf
    for c in all_roots
        vals = orbit(c, NPERIOD)
        if abs(vals[NPERIOD]) > 1.0e-9
            println("bad residual for root $c: $(vals[NPERIOD])")
            continue
        end
        if any(abs(vals[k]) < 1.0e-7 for k in 1:NPERIOD - 1)
            continue
        end
        min_intermediate = min(min_intermediate, minimum(abs.(vals[1:NPERIOD - 1])))
        push!(centres, c)
    end
    println("primitive centres: $(length(centres))")
    println("min |z_k| (k<12) among primitive centres: $min_intermediate")

    # Remove duplicates (should not occur) and sort.
    sort!(centres, by = c -> (real(c), imag(c)))
    uniq = ComplexF64[]
    for c in centres
        if isempty(uniq) || abs(c - uniq[end]) > 1.0e-9
            push!(uniq, c)
        end
    end
    @assert length(uniq) == length(centres)
    centres = uniq

    # Refine real-axis centres with a real Newton iteration and set y = 0 exactly.
    nreal = 0
    refined = ComplexF64[]
    for c in centres
        if abs(imag(c)) < 1.0e-9
            ok, xr = newton_real(real(c), NPERIOD)
            if ok
                push!(refined, ComplexF64(xr, 0.0))
                nreal += 1
            else
                push!(refined, ComplexF64(real(c), 0.0))
                nreal += 1
            end
        else
            push!(refined, c)
        end
    end
    centres = refined

    open("centres.csv", "w") do io
        println(io, "x,y")
        for c in centres
            if imag(c) == 0.0
                print(io, @sprintf("%.17f", real(c)), ",0.00000000000000000\n")
            else
                print(io, @sprintf("%.17f", real(c)), ",", @sprintf("%.17f", imag(c)), "\n")
            end
        end
    end

    open("results.json", "w") do io
        println(io, "{\"centres\": $(length(centres)), \"real\": $nreal}")
    end
    println("wrote centres.csv and results.json: centres=$(length(centres)), real=$nreal")
end

main()
