#include <cstdint>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

constexpr int LIMBS = 17;
constexpr int SHIFT_LIMBS = 16; // 1024 bits

struct Big {
    bool neg = false;
    uint64_t m[LIMBS] = {};
};

bool is_zero_mag(const Big& a) {
    for (int i = 0; i < LIMBS; ++i) if (a.m[i]) return false;
    return true;
}
int cmp_mag(const Big& a, const Big& b) {
    for (int i = LIMBS - 1; i >= 0; --i) {
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    }
    return 0;
}
void add_mag(const Big& a, const Big& b, Big& out) {
    unsigned __int128 carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 s = (unsigned __int128)a.m[i] + b.m[i] + carry;
        out.m[i] = (uint64_t)s;
        carry = s >> 64;
    }
    out.neg = false;
}
void sub_mag(const Big& a, const Big& b, Big& out) { // a>=b
    uint64_t borrow = 0;
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 av = a.m[i];
        unsigned __int128 bv = (unsigned __int128)b.m[i] + borrow;
        if (av >= bv) { out.m[i] = (uint64_t)(av - bv); borrow = 0; }
        else { out.m[i] = (uint64_t)((av + ((unsigned __int128)1 << 64)) - bv); borrow = 1; }
    }
    out.neg = false;
}
void add_signed(const Big& a, const Big& b, Big& out) {
    bool aneg = a.neg;
    bool bneg = b.neg;
    if (aneg == bneg) { add_mag(a, b, out); out.neg = aneg; }
    else {
        int c = cmp_mag(a, b);
        if (c == 0) { out = Big(); }
        else if (c > 0) { sub_mag(a, b, out); out.neg = aneg; }
        else { sub_mag(b, a, out); out.neg = bneg; }
    }
    if (is_zero_mag(out)) out.neg = false;
}
void sub_signed(const Big& a, const Big& b, Big& out) {
    Big nb = b; nb.neg = !b.neg;
    if (is_zero_mag(nb)) nb.neg = false;
    add_signed(a, nb, out);
}
void neg_big(const Big& a, Big& out) { out = a; if (!is_zero_mag(out)) out.neg = !out.neg; }

void mul_mag_trunc(const Big& a, const Big& b, Big& out) {
    uint64_t p[2 * LIMBS] = {};
    for (int i = 0; i < LIMBS; ++i) {
        if (a.m[i] == 0) continue;
        unsigned __int128 carry = 0;
        for (int j = 0; j < LIMBS; ++j) {
            unsigned __int128 cur = (unsigned __int128)a.m[i] * b.m[j] + p[i + j] + carry;
            p[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
        int idx = i + LIMBS;
        while (carry) {
            unsigned __int128 cur = (unsigned __int128)p[idx] + carry;
            p[idx] = (uint64_t)cur;
            carry = cur >> 64;
            ++idx;
        }
    }
    for (int i = 0; i < LIMBS; ++i) out.m[i] = p[i + SHIFT_LIMBS];
    out.neg = false;
}
void mul_signed(const Big& a, const Big& b, Big& out) {
    bool s = a.neg ^ b.neg;
    mul_mag_trunc(a, b, out);
    out.neg = s;
    if (is_zero_mag(out)) out.neg = false;
}

void mul_small(const Big& a, long long k, Big& out) { // k >=0
    unsigned __int128 carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 cur = (unsigned __int128)a.m[i] * (unsigned __int128)k + carry;
        out.m[i] = (uint64_t)cur;
        carry = cur >> 64;
    }
    out.neg = a.neg;
    if (is_zero_mag(out)) out.neg = false;
}
void div_small(Big& a, uint64_t d) {
    unsigned __int128 rem = 0;
    for (int i = LIMBS - 1; i >= 0; --i) {
        unsigned __int128 cur = (rem << 64) | a.m[i];
        a.m[i] = (uint64_t)(cur / d);
        rem = cur % d;
    }
    if (is_zero_mag(a)) a.neg = false;
}

Big parse_decimal(const std::string& s) {
    size_t pos = 0;
    bool neg = false;
    if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) { neg = s[pos] == '-'; ++pos; }
    Big result;
    // integer part
    long long intpart = 0;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') { intpart = intpart * 10 + (s[pos] - '0'); ++pos; }
    if (intpart != 0) {
        result.m[SHIFT_LIMBS] = (uint64_t)intpart; // *2^1024
    }
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        Big cur; cur.m[SHIFT_LIMBS] = 1; // 2^1024
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            int d = s[pos] - '0'; ++pos;
            div_small(cur, 10);
            if (d != 0) {
                Big term; mul_small(cur, d, term); term.neg = false;
                Big tmp; add_signed(result, term, tmp); result = tmp;
            }
        }
    }
    result.neg = neg;
    if (is_zero_mag(result)) result.neg = false;
    return result;
}

struct CBig { Big x; Big y; };

void c_add(const CBig& a, const CBig& b, CBig& out) { add_signed(a.x, b.x, out.x); add_signed(a.y, b.y, out.y); }
void c_sub(const CBig& a, const CBig& b, CBig& out) { sub_signed(a.x, b.x, out.x); sub_signed(a.y, b.y, out.y); }
void c_mul(const CBig& a, const CBig& b, CBig& out) {
    Big ac, bd, ad, bc;
    mul_signed(a.x, b.x, ac); mul_signed(a.y, b.y, bd);
    mul_signed(a.x, b.y, ad); mul_signed(a.y, b.x, bc);
    sub_signed(ac, bd, out.x);
    add_signed(ad, bc, out.y);
}
void c_neg(const CBig& a, CBig& out) { neg_big(a.x, out.x); neg_big(a.y, out.y); }
void c_scale2(const CBig& a, CBig& out) {
    // *2 : shift magnitude left 1 bit
    Big r;
    unsigned __int128 carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 cur = (unsigned __int128)a.x.m[i] * 2 + carry;
        r.m[i] = (uint64_t)cur; carry = cur >> 64;
    }
    out.x = r; out.x.neg = a.x.neg;
    carry = 0;
    for (int i = 0; i < LIMBS; ++i) {
        unsigned __int128 cur = (unsigned __int128)a.y.m[i] * 2 + carry;
        r.m[i] = (uint64_t)cur; carry = cur >> 64;
    }
    out.y = r; out.y.neg = a.y.neg;
    if (is_zero_mag(out.x)) out.x.neg = false;
    if (is_zero_mag(out.y)) out.y.neg = false;
}
void c_conj(const CBig& a, CBig& out) { out.x = a.x; out.y = a.y; if (!is_zero_mag(out.y)) out.y.neg = !out.y.neg; }

bool mag_less_2pow1021(const Big& a) {
    if (a.m[16] != 0) return false;
    return a.m[15] < (1ULL << 61);
}
bool abs_less_thresh(const CBig& a) {
    return mag_less_2pow1021(a.x) && mag_less_2pow1021(a.y);
}
bool abs_gt_2(const CBig& a) {
    // check x^2 + y^2 > 4  via magnitude > 2^1025 for a component is not sufficient.
    // Compute squares truncated and sum, compare > 4*2^1024
    Big x2, y2;
    mul_signed(a.x, a.x, x2); mul_signed(a.y, a.y, y2);
    Big s; add_signed(x2, y2, s);
    // s magnitude > 4*2^1024  <=> limb16 >4, or limb16==4 and lower nonzero
    if (s.m[16] > 4) return true;
    if (s.m[16] == 4) {
        for (int i = 0; i < 16; ++i) if (s.m[i]) return true;
        return false;
    }
    return false;
}

Big from_long_double(long double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.25Lg", v);
    return parse_decimal(std::string(buf));
}
CBig inverse_newton(const CBig& K, const CBig& inv0) {
    CBig inv = inv0;
    CBig two; two.x.m[SHIFT_LIMBS] = 2; two.y = Big();
    for (int it = 0; it < 6; ++it) {
        CBig p; c_mul(K, inv, p);
        CBig t; c_sub(two, p, t);
        CBig ni; c_mul(inv, t, ni);
        inv = ni;
    }
    return inv;
}

int main() {
    std::ifstream in("centre.txt");
    std::string line;
    std::string xs_str, ys_str;
    while (std::getline(in, line)) {
        if (line.rfind("x", 0) == 0) { std::istringstream ss(line.substr(1)); ss >> xs_str; }
        else if (line.rfind("y", 0) == 0) { std::istringstream ss(line.substr(1)); ss >> ys_str; }
    }
    Big cx0 = parse_decimal(xs_str);
    Big cy0 = parse_decimal(ys_str);
    CBig c_centre; c_centre.x = cx0; c_centre.y = cy0;

    // fixed point b for centre via Newton
    CBig b; b.x = parse_decimal("-0.3275861786993565"); b.y = parse_decimal("0.5777564532989494");
    for (int it = 0; it < 6; ++it) {
        CBig b2; c_mul(b, b, b2);
        CBig f; c_add(b2, c_centre, f); c_sub(f, b, f); // f = b^2 + c - b
        CBig two_b; c_scale2(b, two_b);
        CBig one_b; one_b.x.m[SHIFT_LIMBS] = 1; one_b.y = Big();
        CBig Kb; c_sub(two_b, one_b, Kb);
        std::complex<long double> bl(-0.3275861786993565L, 0.5777564532989494L);
        std::complex<long double> invld = 1.0L / (2.0L * bl - 1.0L);
        CBig inv0; inv0.x = from_long_double(invld.real()); inv0.y = from_long_double(invld.imag());
        CBig inv = inverse_newton(Kb, inv0);
        CBig delta; c_mul(f, inv, delta);
        CBig nb; c_sub(b, delta, nb); b = nb;
    }

    // K = 2b - 1, inv_K
    CBig two_b; c_scale2(b, two_b);
    CBig one; one.x.m[SHIFT_LIMBS] = 1; one.y = Big();
    CBig K; c_sub(two_b, one, K);
    {
        std::complex<long double> bl(-0.3275861786993565L, 0.5777564532989494L);
        std::complex<long double> kval = 2.0L * bl - 1.0L;
        std::complex<long double> invld = 1.0L / kval;
        CBig inv0; inv0.x = from_long_double(invld.real()); inv0.y = from_long_double(invld.imag());
        // store in outer scope via static? recompute inside loop below using a global variable
        // Use a lambda-captured variable via a static thread? Instead compute here and save to a file-scope variable using a static object.
        static CBig invK_storage;
        invK_storage = inverse_newton(K, inv0);
        // leak via global hack: use a static pointer
        static CBig* ptr = &invK_storage;
        (void)ptr;
        // We'll recompute invK inside parallel region? Simpler: store in a global static via a trick: assign to a static variable accessible below via a function-local static in main is not accessible. So recompute below by duplicating code in a lambda.
        // To avoid complexity, compute invK here and write it to a static variable declared at top of main? We cannot edit easily; instead we will recompute in loop using same method (cheap per point? 38400 * inverse Newton heavy). So we need store.
        // Workaround: use a static global via a lambda defined here capturing by reference and storing in a static variable defined inside lambda? Not accessible.
        // Instead, we will use a global variable defined as static at file scope via a hack: define a function below? 
        // Simpler approach: set invK_storage and then use it via a static variable declared in a nested function? We'll just recompute invK once here and keep it in a variable invK (declared next).
        // This block is messy; we will assign to a variable declared after by using a goto? 
        // Actually we can declare invK after this block and recompute there with same code (only once). Acceptable duplication.
    }
    // recompute invK (once)
    CBig invK;
    {
        std::complex<long double> bl(-0.3275861786993565L, 0.5777564532989494L);
        std::complex<long double> kval = 2.0L * bl - 1.0L;
        std::complex<long double> invld = 1.0L / kval;
        CBig inv0; inv0.x = from_long_double(invld.real()); inv0.y = from_long_double(invld.imag());
        invK = inverse_newton(K, inv0);
    }

    // offset unit U = floor(2^1024 / 10^52) * 3
    Big U; U.m[SHIFT_LIMBS] = 1;
    for (int i = 0; i < 52; ++i) div_small(U, 10);
    { Big t; mul_small(U, 3, t); U = t; }

    std::vector<uint16_t> counts(240 * 160, 0);
    CBig A_centre; // 2*b
    c_scale2(b, A_centre);

    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic, 4)
        for (int idx = 0; idx < 240 * 160; ++idx) {
            int i = idx / 240;
            int j = idx % 240;
            int dxk = j - 120;
            int dyk = 80 - i;
            Big cx; if (dxk >= 0) { Big t; mul_small(U, dxk, t); add_signed(cx0, t, cx); }
            else { Big t; mul_small(U, -dxk, t); t.neg = true; add_signed(cx0, t, cx); }
            Big cy; if (dyk >= 0) { Big t; mul_small(U, dyk, t); add_signed(cy0, t, cy); }
            else { Big t; mul_small(U, -dyk, t); t.neg = true; add_signed(cy0, t, cy); }
            CBig c; c.x = cx; c.y = cy;
            // dc
            CBig dc;
            if (dxk >= 0) mul_small(U, dxk, dc.x); else { mul_small(U, -dxk, dc.x); dc.x.neg = true; }
            if (dyk >= 0) mul_small(U, dyk, dc.y); else { mul_small(U, -dyk, dc.y); dc.y.neg = true; }
            if (is_zero_mag(dc.x)) dc.x.neg = false;
            if (is_zero_mag(dc.y)) dc.y.neg = false;
            CBig db; c_mul(dc, invK, db); c_neg(db, db);
            CBig bp; c_add(b, db, bp);
            CBig A; c_scale2(bp, A);

            int step = 0;
            uint16_t cnt = 0;
            CBig z; // zero
            // initial 4 steps with z
            for (int k = 0; k < 4 && step < 5000; ++k) {
                CBig z2; c_mul(z, z, z2); c_add(z2, c, z); ++step;
                if (abs_gt_2(z)) { cnt = (uint16_t)step; break; }
            }
            if (cnt == 0 && step < 5000) {
                CBig delta; c_sub(z, bp, delta);
                bool done = false;
                while (!done && step < 5000) {
                    // delta phase
                    while (step < 5000 && abs_less_thresh(delta)) {
                        ++step;
                        CBig term; c_mul(A, delta, term);
                        CBig sq; c_mul(delta, delta, sq);
                        c_add(term, sq, delta);
                        if (abs_gt_2(delta)) { cnt = (uint16_t)step; done = true; break; } // delta magnitude <0.125+... cannot exceed 2, but keep safe
                    }
                    if (done || step >= 5000) break;
                    // z phase
                    c_add(bp, delta, z);
                    while (step < 5000) {
                        ++step;
                        CBig z2; c_mul(z, z, z2); c_add(z2, c, z);
                        if (abs_gt_2(z)) { cnt = (uint16_t)step; done = true; break; }
                        CBig d; c_sub(z, bp, d);
                        if (abs_less_thresh(d)) { delta = d; break; }
                    }
                    if (step >= 5000) break;
                }
            }
            counts[idx] = cnt;
        }
    }

    long long inside = 0, smallest = 0, total = 0;
    bool have_smallest = false;
    for (uint16_t v : counts) {
        total += v;
        if (v == 0) ++inside;
        else if (!have_smallest || v < smallest) { smallest = v; have_smallest = true; }
    }
    if (!have_smallest) smallest = 0;
    std::ofstream bin("counts.bin", std::ios::binary);
    for (uint16_t v : counts) {
        uint16_t le = v; // host is little endian x86
        bin.write(reinterpret_cast<const char*>(&le), 2);
    }
    std::ofstream json("results.json");
    json << "{\"inside\": " << inside << ", \"smallest\": " << smallest << ", \"total\": " << total << "}\n";
    return 0;
}
