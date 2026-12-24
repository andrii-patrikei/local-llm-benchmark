// Deep zoom with own big numbers: fixed point, one part before the point and four after it (256 bits, 77 digits).
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

typedef unsigned long long Part;
typedef unsigned __int128 Two;
const int L = 5, COLS = 240, ROWS = 160, STEPS = 5000;

struct Big {
    Part w[L] = {};                                       // the lowest part first, negative numbers as two's complement
    bool negative() const { return w[L - 1] >> 63; }
};
Big operator+(const Big& a, const Big& b) {
    Big r;
    Two c = 0;
    for (int i = 0; i < L; ++i) { c += (Two)a.w[i] + b.w[i]; r.w[i] = (Part)c; c >>= 64; }
    return r;
}
Big operator-(const Big& a) {
    Big r;
    Two c = 1;
    for (int i = 0; i < L; ++i) { c += (Part)~a.w[i]; r.w[i] = (Part)c; c >>= 64; }
    return r;
}
Big operator-(const Big& a, const Big& b) { return a + -b; }
Big operator*(const Big& p, const Big& q) {
    const Big a = p.negative() ? -p : p, b = q.negative() ? -q : q;
    Part t[2 * L] = {};
    for (int i = 0; i < L; ++i) {
        Two c = 0;
        for (int j = 0; j < L; ++j) { c += (Two)a.w[i] * b.w[j] + t[i + j]; t[i + j] = (Part)c; c >>= 64; }
        t[i + L] = (Part)c;
    }
    Big r;
    for (int i = 0; i < L; ++i) r.w[i] = t[i + L - 1];
    return p.negative() != q.negative() ? -r : r;
}
Big whole(long long n) {
    Big r;
    r.w[L - 1] = (Part)n;
    return r;
}
Big tenth(Big a) {                                        // a >= 0
    Two rest = 0;
    for (int i = L - 1; i >= 0; --i) { rest = (rest << 64) + a.w[i]; a.w[i] = (Part)(rest / 10); rest %= 10; }
    return a;
}
Big read(const std::string& s) {                          // -0.1010...
    const size_t from = s[0] == '-', point = s.find('.');
    Big r;
    for (size_t i = s.size() - 1; i > point; --i) r = tenth(r + whole(s[i] - '0'));
    r = r + whole(std::stoll(s.substr(from, point - from)));
    return from ? -r : r;
}
Big times(const Big& a, int n) { return a * whole(n); }

int main() {
    std::ifstream in("centre.txt");
    std::string name, x, y;
    in >> name >> x >> name >> y;
    const Big cx = read(x), cy = read(y), four = whole(4);
    Big step = whole(3);
    for (int i = 0; i < 52; ++i) step = tenth(step);
    std::vector<uint16_t> count(COLS * ROWS);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < ROWS; ++i) {
        const Big b = cy + times(step, 80 - i);
        for (int j = 0; j < COLS; ++j) {
            const Big a = cx + times(step, j - 120);
            Big re, im;
            for (int n = 1; n <= STEPS; ++n) {
                const Big mixed = re * im;
                re = re * re - im * im + a;
                im = mixed + mixed + b;
                if ((four - (re * re + im * im)).negative()) { count[i * COLS + j] = (uint16_t)n; break; }
            }
        }
    }
    long long inside = 0, total = 0;
    int smallest = STEPS;
    for (int c : count) { inside += c == 0; total += c; if (c && c < smallest) smallest = c; }
    std::ofstream("counts.bin", std::ios::binary).write(reinterpret_cast<const char*>(count.data()), (std::streamsize)(count.size() * 2));
    std::ofstream("results.json") << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
}
