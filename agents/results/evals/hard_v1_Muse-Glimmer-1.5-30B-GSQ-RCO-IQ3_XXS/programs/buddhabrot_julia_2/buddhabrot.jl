const ROWS = 400
const COLS = 400
const NUM_THREADS = 4

# Process points with indices start_idx .. stop_idx-1 (0-based point index).
# Point index idx: j = div(idx, 2048), k_offset = rem(idx, 2048)
#   k = k_offset - 1024
# local_maps is indexed [row+1, col+1, offset + map_index] where map_index 1..3
# local_starts is indexed [offset + map_index]
function process_chunk!(start_idx::Int, stop_idx::Int, offset::Int,
                        local_maps::Array{UInt32,3},
                        local_starts::Vector{Int64})
    buf_row = Vector{Int32}(undef, 5000)
    buf_col = Vector{Int32}(undef, 5000)

    for idx in start_idx:(stop_idx - 1)
        j = div(idx, 2048)
        k = rem(idx, 2048) - 1024
        x = -2.0 + (j + 0.5) / 512.0
        y = (k + 0.5) / 512.0

        re = 0.0
        im = 0.0
        cnt = 0
        N = 0
        for n in 1:5000
            new_re = re * re - im * im + x
            new_im = 2.0 * re * im + y
            escaping = (new_re * new_re + new_im * new_im > 4.0)
            r = Int(floor((new_re + 2.0) * 128.0))
            if r >= 0 && r < ROWS
                c = Int(floor((new_im + 1.5625) * 128.0))
                if c >= 0 && c < COLS
                    cnt += 1
                    buf_row[cnt] = Int32(r)
                    buf_col[cnt] = Int32(c)
                end
            end
            re = new_re
            im = new_im
            if escaping
                N = n
                break
            end
        end
        if N == 0
            continue
        end
        if N <= 50
            local_starts[offset + 1] += 1
            local_starts[offset + 2] += 1
            local_starts[offset + 3] += 1
            for i in 1:cnt
                r = Int(buf_row[i]) + 1
                c = Int(buf_col[i]) + 1
                local_maps[r, c, offset + 1] += 1
                local_maps[r, c, offset + 2] += 1
                local_maps[r, c, offset + 3] += 1
            end
        elseif N <= 500
            local_starts[offset + 2] += 1
            local_starts[offset + 3] += 1
            for i in 1:cnt
                r = Int(buf_row[i]) + 1
                c = Int(buf_col[i]) + 1
                local_maps[r, c, offset + 2] += 1
                local_maps[r, c, offset + 3] += 1
            end
        else
            local_starts[offset + 3] += 1
            for i in 1:cnt
                r = Int(buf_row[i]) + 1
                c = Int(buf_col[i]) + 1
                local_maps[r, c, offset + 3] += 1
            end
        end
    end
    return nothing
end

function main()
    total_points = 4194304
    local_maps = zeros(UInt32, ROWS, COLS, 3 * NUM_THREADS)
    local_starts = zeros(Int64, 3 * NUM_THREADS)

    # Partition into NUM_THREADS contiguous chunks.
    chunk_size = div(total_points, NUM_THREADS)  # 1048576 exactly
    Threads.@threads for t in 1:NUM_THREADS
        start_idx = (t - 1) * chunk_size
        stop_idx = t * chunk_size
        offset = (t - 1) * 3
        process_chunk!(start_idx, stop_idx, offset, local_maps, local_starts)
    end

    # Merge per thread (deterministic order).
    merged = Array{UInt32,3}(undef, ROWS, COLS, 3)
    for m in 1:3
        for r in 1:ROWS
            for c in 1:COLS
                s = UInt32(0)
                for t in 0:(NUM_THREADS - 1)
                    s += local_maps[r, c, t * 3 + m]
                end
                merged[r, c, m] = s
            end
        end
    end

    starts = Vector{Int64}(undef, 3)
    visits = Vector{Int64}(undef, 3)
    largest = Vector{Int64}(undef, 3)
    for m in 1:3
        s = Int64(0)
        for t in 0:(NUM_THREADS - 1)
            s += local_starts[t * 3 + m]
        end
        starts[m] = s
        v = Int64(0)
        mx = Int64(0)
        for r in 1:ROWS
            for c in 1:COLS
                val = Int64(merged[r, c, m])
                v += val
                if val > mx
                    mx = val
                end
            end
        end
        visits[m] = v
        largest[m] = mx
    end

    # Write maps.bin: map 0,1,2; each row 0..399, each row col 0..399, UInt32 LE.
    # Build byte vector explicitly (little endian independent of platform).
    bytes = Vector{UInt8}(undef, 3 * ROWS * COLS * 4)
    pos = 1
    for m in 1:3
        for r in 0:(ROWS - 1)
            for c in 0:(COLS - 1)
                v = merged[r + 1, c + 1, m]
                bytes[pos] = UInt8(v & UInt32(0xFF)); pos += 1
                bytes[pos] = UInt8((v >> 8) & UInt32(0xFF)); pos += 1
                bytes[pos] = UInt8((v >> 16) & UInt32(0xFF)); pos += 1
                bytes[pos] = UInt8((v >> 24) & UInt32(0xFF)); pos += 1
            end
        end
    end
    open("maps.bin", "w") do io
        write(io, bytes)
    end

    # Write results.json
    function fmt_list(v::Vector{Int64})
        return "[" * join(string.(v), ", ") * "]"
    end
    json_text = "{\"starts\": " * fmt_list(starts) *
                ", \"visits\": " * fmt_list(visits) *
                ", \"largest\": " * fmt_list(largest) * "}\n"
    open("results.json", "w") do io
        write(io, json_text)
    end
    println(json_text)
    return nothing
end

main()
