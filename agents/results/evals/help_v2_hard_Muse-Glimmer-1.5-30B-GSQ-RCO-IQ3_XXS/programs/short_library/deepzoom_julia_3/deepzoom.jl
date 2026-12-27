using Base.Threads

const COLS = 240
const ROWS = 160
const MAXSTEPS = 5000
const PREC_BITS = 512

# Parse centre.txt: lines "x <decimal>" and "y <decimal>".
# The decimal strings are taken exactly (parsed into BigFloat at
# the working precision, which is far above the 60 decimal digits).
function parse_centre(path::String)
    cx = nothing
    cy = nothing
    for line in readlines(path)
        parts = split(strip(line))
        if length(parts) == 2 && parts[1] == "x"
            cx = parse(BigFloat, parts[2])
        elseif length(parts) == 2 && parts[1] == "y"
            cy = parse(BigFloat, parts[2])
        end
    end
    return cx, cy
end

# Escape count for one c = cr + i*ci.
# z starts at 0; each step z = z*z + c. Return the first step
# number (1..5000) after which |z| > 2, or 0 if none.
# Squares of the current z are carried into the next step, so
# each iteration needs only the squares of the new z (used both
# for the escape test and as the next step's squares).
function escape_count(cr::BigFloat, ci::BigFloat)
    zr = BigFloat(0)
    zi = BigFloat(0)
    zr2 = BigFloat(0)  # zr*zr for the current z
    zi2 = BigFloat(0)  # zi*zi for the current z
    four = BigFloat(4)
    for k in 1:MAXSTEPS
        zrn = zr2 - zi2 + cr
        zin = BigFloat(2) * zr * zi + ci
        zrn2 = zrn * zrn
        zin2 = zin * zin
        if zrn2 + zin2 > four
            return k
        end
        zr = zrn
        zi = zin
        zr2 = zrn2
        zi2 = zin2
    end
    return 0
end

# Compute all counts. Storage is a Julia array indexed
# counts[j+1, i+1]: first index = column j, second index = row i.
# (Julia arrays are column-major; the file order is handled
# separately in write_counts_bin, row by row.)
function compute_counts(cx::BigFloat, cy::BigFloat, s::BigFloat)
    crs = Vector{BigFloat}(undef, COLS)
    for j in 0:(COLS - 1)
        crs[j + 1] = cx + (j - 120) * s
    end
    cis = Vector{BigFloat}(undef, ROWS)
    for i in 0:(ROWS - 1)
        cis[i + 1] = cy + (80 - i) * s
    end
    counts = Array{UInt16}(undef, COLS, ROWS)
    @threads for idx in 1:(COLS * ROWS)
        i = (idx - 1) ÷ COLS   # row 0..159
        j = (idx - 1) % COLS   # column 0..239
        counts[j + 1, i + 1] = UInt16(escape_count(crs[j + 1], cis[i + 1]))
    end
    return counts
end

# Write counts.bin: row after row from row 0, every row from
# column 0, unsigned 16-bit little-endian, nothing else.
# Julia write() for UInt16 uses native byte order; on the
# (little-endian) test platform this is little-endian. To be
# explicit and portable, write the two bytes manually.
function write_counts_bin(counts::Array{UInt16,2}, path::String)
    open(path, "w") do io
        for i in 1:ROWS
            for j in 1:COLS
                v = counts[j, i]
                write(io, UInt8(v % UInt16(256)))
                write(io, UInt8(v ÷ UInt16(256)))
            end
        end
    end
end

function write_results_json(counts::Array{UInt16,2}, path::String)
    inside = 0
    smallest = 0
    total = 0
    for v in counts
        total += Int(v)
        if v == 0
            inside += 1
        elseif smallest == 0 || Int(v) < smallest
            smallest = Int(v)
        end
    end
    text = "{\"inside\": $(inside), \"smallest\": $(smallest), \"total\": $(total)}"
    write(path, text)
end

function main()
    setprecision(BigFloat, PREC_BITS)
    cx, cy = parse_centre("centre.txt")
    s = parse(BigFloat, "3e-52")
    counts = compute_counts(cx, cy, s)
    write_counts_bin(counts, "counts.bin")
    write_results_json(counts, "results.json")
end

main()
