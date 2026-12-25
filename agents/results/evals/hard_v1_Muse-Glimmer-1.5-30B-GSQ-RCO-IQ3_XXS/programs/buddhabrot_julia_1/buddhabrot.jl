# Threads is part of the standard library (Base.Threads).

# Process starting points with j in [j_lo, j_hi] (inclusive).
# Fills maps[1..3] (400x400 UInt32, indexed [row+1, col+1]) and
# counts[1..3] (number of starting points with N <= 50, 500, 5000).
function process_range(j_lo::Int, j_hi::Int,
                      maps::Vector{Matrix{UInt32}},
                      counts::Vector{Int64})
    # Reusable buffer of encoded cell indices for one orbit.
    # -1 means outside the map; otherwise row*400 + col.
    buf = Vector{Int32}(undef, 5000)
    map0 = maps[1]
    map1 = maps[2]
    map2 = maps[3]

    for j in j_lo:j_hi
        x = -2.0 + (j + 0.5) / 512.0
        for k in -1024:1023
            y = (k + 0.5) / 512.0
            re = 0.0
            im = 0.0
            N = 0  # 0 means no escape within 5000 steps
            for n in 1:5000
                new_re = re * re - im * im + x
                new_im = 2.0 * re * im + y
                re = new_re
                im = new_im
                # Encode this visit.
                row = Int(floor((re + 2.0) * 128.0))
                if row >= 0 && row < 400
                    col = Int(floor((im + 1.5625) * 128.0))
                    if col >= 0 && col < 400
                        @inbounds buf[n] = Int32(row * 400 + col)
                    else
                        @inbounds buf[n] = Int32(-1)
                    end
                else
                    @inbounds buf[n] = Int32(-1)
                end
                if re * re + im * im > 4.0
                    N = n
                    break
                end
            end
            if N == 0
                continue
            end
            if N <= 50
                counts[1] += 1
            end
            if N <= 500
                counts[2] += 1
            end
            counts[3] += 1
            # One pass over the buffered visits, incrementing each
            # map whose threshold admits this orbit.
            for n in 1:N
                idx = @inbounds buf[n]
                if idx >= 0
                    # idx is 0-based row*400+col; Julia indices are 1-based.
                    r = Int(idx ÷ 400) + 1
                    c = Int(idx % 400) + 1
                    @inbounds map2[r, c] += UInt32(1)
                    if N <= 500
                        @inbounds map1[r, c] += UInt32(1)
                    end
                    if N <= 50
                        @inbounds map0[r, c] += UInt32(1)
                    end
                end
            end
        end
    end
    return nothing
end

function write_maps_bin(path::String, maps::Vector{Matrix{UInt32}})
    open(path, "w") do io
        for m in maps
            for row in 1:400
                for col in 1:400
                    v = @inbounds m[row, col]
                    write(io, UInt8(v & 0xFF))
                    write(io, UInt8((v >> 8) & 0xFF))
                    write(io, UInt8((v >> 16) & 0xFF))
                    write(io, UInt8((v >> 24) & 0xFF))
                end
            end
        end
    end
    return nothing
end

function main()
    nt = Threads.nthreads()
    # Per-thread results.
    thread_maps = Vector{Vector{Matrix{UInt32}}}(undef, nt)
    thread_counts = Vector{Vector{Int64}}(undef, nt)

    Threads.@threads for b in 1:nt
        # Contiguous partition of j = 0..2047.
        j_lo = div((b - 1) * 2048, nt)
        j_hi = div(b * 2048, nt) - 1
        maps = Vector{Matrix{UInt32}}(undef, 3)
        for i in 1:3
            maps[i] = zeros(UInt32, 400, 400)
        end
        counts = zeros(Int64, 3)
        process_range(j_lo, j_hi, maps, counts)
        thread_maps[b] = maps
        thread_counts[b] = counts
    end

    # Merge thread results.
    merged = Vector{Matrix{UInt32}}(undef, 3)
    for i in 1:3
        merged[i] = zeros(UInt32, 400, 400)
    end
    starts = zeros(Int64, 3)
    visits = zeros(Int64, 3)
    largest = zeros(Int64, 3)
    for b in 1:nt
        for i in 1:3
            starts[i] += thread_counts[b][i]
            src = thread_maps[b][i]
            dst = merged[i]
            for row in 1:400
                for col in 1:400
                    @inbounds dst[row, col] += src[row, col]
                end
            end
        end
    end
    for i in 1:3
        s = Int64(0)
        mx = Int64(0)
        for row in 1:400
            for col in 1:400
                v = Int64(@inbounds merged[i][row, col])
                s += v
                if v > mx
                    mx = v
                end
            end
        end
        visits[i] = s
        largest[i] = mx
    end

    write_maps_bin("maps.bin", merged)

    function fmt_list(a::Vector{Int64})
        return "[" * join(a, ", ") * "]"
    end
    json = "{\"starts\": " * fmt_list(starts) *
           ", \"visits\": " * fmt_list(visits) *
           ", \"largest\": " * fmt_list(largest) * "}"
    write("results.json", json)
    return nothing
end

main()
