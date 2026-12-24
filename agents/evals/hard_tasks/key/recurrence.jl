# The table as bits, 50 MB. It is symmetric, so a row is also a column.
const DELAY, LIMIT, APART, DIAGONAL, VERTICAL = 25, 1400, 118, 20, 5

meet(s, i, j) = abs(i - j) >= APART && abs(s[i] - s[j]) <= LIMIT && abs(s[i+DELAY] - s[j+DELAY]) <= LIMIT && abs(s[i+2DELAY] - s[j+2DELAY]) <= LIMIT

function row!(table, lines, s, n, i)                          # one row of the table, and the lengths of its runs
    run = ones = 0
    @inbounds for j in 1:n
        if meet(s, i, j)
            table[(j-1)>>6+1, i] |= UInt64(1) << ((j - 1) & 63)
            ones += 1
            run += 1
        elseif run > 0
            lines[run] += 1
            run = 0
        end
    end
    run > 0 && (lines[run] += 1)
    ones
end

function diagonal!(lines, s, n, lag)
    run = 0
    @inbounds for i in 1:n-lag
        if meet(s, i, i + lag)
            run += 1
        elseif run > 0
            lines[run] += 1
            run = 0
        end
    end
    run > 0 && (lines[run] += 1)
    nothing
end

function closed(table, n, i)                                  # pairs (j, k) that i meets and that meet each other
    c = 0
    @inbounds for j in 1:n
        (table[(j-1)>>6+1, i] >> ((j - 1) & 63)) & 1 == 0 && continue
        @simd for w in 1:size(table, 1)
            c += count_ones(table[w, i] & table[w, j])
        end
    end
    c
end

"f(k, lines) for every k in ks, in 32 parts. Every part counts its own lines. Returns the sum of what f gives, and of the lines."
function spread(f, ks, n)
    tasks = map(1:32) do part
        Threads.@spawn begin
            lines, total = zeros(Int, n), 0
            for k in ks[part:32:end]
                total += f(k, lines)
            end
            total, lines
        end
    end
    all = fetch.(tasks)
    sum(first, all), sum(last, all)
end

function main()
    s = parse.(Int, readlines("signal.csv")[2:end])
    n = length(s) - 2 * DELAY
    table, degree = zeros(UInt64, cld(n, 64), n), zeros(Int, n)
    ones, vertical = spread((i, lines) -> (degree[i] = row!(table, lines, s, n, i)), 1:n, n)
    _, diagonal = spread((lag, lines) -> (diagonal!(lines, s, n, lag); 0), APART:n-1, n)      # the lower half has the same lines again
    triangles, _ = spread((i, _) -> closed(table, n, i), 1:n, n)
    pairs = n^2 - n - 2 * sum(n - k for k in 1:APART-1)
    points(lines, from) = sum(l * lines[l] for l in from:n)
    number(lines, from) = sum(lines[from:n])
    p = [diagonal[l] / number(diagonal, DIAGONAL) for l in DIAGONAL:n if diagonal[l] > 0]
    out = Any["ones" => ones, "rate" => ones / pairs, "determinism" => 2 * points(diagonal, DIAGONAL) / ones, "diagonal_mean" => points(diagonal, DIAGONAL) / number(diagonal, DIAGONAL),
        "diagonal_max" => findlast(>(0), diagonal), "entropy" => -sum(p .* log.(p)), "laminarity" => points(vertical, VERTICAL) / ones,
        "vertical_mean" => points(vertical, VERTICAL) / number(vertical, VERTICAL), "vertical_max" => findlast(>(0), vertical), "transitivity" => triangles / sum(d * (d - 1) for d in degree)]
    open(f -> println(f, "{", join(("\"$k\": $v" for (k, v) in out), ", "), "}"), "results.json", "w")
end

main()
