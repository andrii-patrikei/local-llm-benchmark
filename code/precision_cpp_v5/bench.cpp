
// bench.cpp - logistic map x(n+1) = 4*x(n)*(1-x(n)), x(0)=0.1
// Accuracy (double vs MPFR 128/256 bits vs 2048-bit reference) and speed.
// Build: g++ -O2 -Wall -Wextra -o bench bench.cpp -lmpfr -lgmp
#include <mpfr.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static const int STEPS = 400;                 // 400 iterations -> x(0)..x(400)
static const mpfr_prec_t REF_BITS = 2048;

static bool need_header(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return true;
    f.seekg(0, std::ios::end);
    return f.tellg() == 0;
}

static void append_line(const std::string& path, const std::string& header,
                        const std::string& line) {
    if (need_header(path)) {
        std::ofstream h(path, std::ios::app);
        h << header << "\n";
    }
    std::ofstream o(path, std::ios::app);
    o << line << "\n";
}

// one logistic step: x <- 4*x*(1-x), MPFR, round-to-nearest
static inline void step_mpfr(mpfr_t x, mpfr_t tmp) {
    mpfr_ui_sub(tmp, 1, x, MPFR_RNDN);   // tmp = 1 - x
    mpfr_mul_ui(x, x, 4, MPFR_RNDN);     // x = 4*x
    mpfr_mul(x, x, tmp, MPFR_RNDN);      // x = x*(1-x)
}

// decimal string with `sig` significant digits: "d1.d2d3...e<exp>"
// mpfr_get_str convention (MPFR manual + probe): value = 0.d1d2.. x 10^exp
static std::string to_decimal(mpfr_t x, int sig) {
    mpfr_exp_t exp = 0;
    char* digits = mpfr_get_str(nullptr, &exp, 10, (size_t)sig, x, MPFR_RNDN);
    std::string s;
    if (!digits) return "?";
    s.reserve((size_t)sig + 16);
    s += digits[0];
    s += '.';
    s += digits + 1;
    s += 'e';
    s += std::to_string((long)exp - 1);
    mpfr_free_str(digits);
    return s;
}

static void run_reference(const std::string& out) {
    std::ofstream f(out);
    f << "step,x\n";
    mpfr_t x, tmp;
    mpfr_inits2(REF_BITS, x, tmp, (mpfr_ptr)0);
    mpfr_set_str(x, "0.1", 10, MPFR_RNDN);   // rounds to REF_BITS (dest prec)
    for (int n = 0; n <= STEPS; n++) {
        f << n << "," << to_decimal(x, 60) << "\n";
        if (n < STEPS) step_mpfr(x, tmp);
    }
    mpfr_clears(x, tmp, (mpfr_ptr)0);
}

static void run_accuracy(const std::string& errPath, const std::string& accPath) {
    // reference trajectory at 2048 bits, stored as MPFR values
    std::vector<mpfr_t> ref((size_t)STEPS + 1);
    {
        mpfr_t x, tmp;
        mpfr_inits2(REF_BITS, x, tmp, (mpfr_ptr)0);
        mpfr_set_str(x, "0.1", 10, MPFR_RNDN);
        for (int n = 0; n <= STEPS; n++) {
            mpfr_init2(ref[(size_t)n], REF_BITS);
            mpfr_set(ref[(size_t)n], x, MPFR_RNDN);
            if (n < STEPS) step_mpfr(x, tmp);
        }
        mpfr_clears(x, tmp, (mpfr_ptr)0);
    }
    mpfr_t thr, diff;
    mpfr_inits2(REF_BITS, thr, diff, (mpfr_ptr)0);
    mpfr_set_str(thr, "0.000001", 10, MPFR_RNDN);   // 1e-6

    const int precs[] = {53, 128, 256};
    for (int p : precs) {
        int first_bad = -1;
        if (p == 53) {
            double x = strtod("0.1", nullptr);   // correctly-rounded 53-bit "0.1"
            for (int n = 0; n <= STEPS; n++) {
                mpfr_set_d(diff, x, MPFR_RNDN);
                mpfr_sub(diff, diff, ref[(size_t)n], MPFR_RNDN);
                mpfr_abs(diff, diff, MPFR_RNDN);
                double e = mpfr_get_ld(diff, MPFR_RNDN);
                double lg = (e > 0.0) ? std::log10(e) : -999.0;
                char buf[64];
                snprintf(buf, sizeof buf, "C++,53,%d,%.6g", n, lg);
                append_line(errPath, "language,bits,step,log10_abs_err", buf);
                if (first_bad < 0 && mpfr_cmp(diff, thr) > 0) first_bad = n;
                x = 4.0 * x * (1.0 - x);
            }
        } else {
            mpfr_t x, tmp;
            mpfr_inits2((mpfr_prec_t)p, x, tmp, (mpfr_ptr)0);
            mpfr_set_str(x, "0.1", 10, MPFR_RNDN);  // string -> p bits (dest prec)
            for (int n = 0; n <= STEPS; n++) {
                mpfr_set(diff, x, MPFR_RNDN);       // widening, exact
                mpfr_sub(diff, diff, ref[(size_t)n], MPFR_RNDN);
                mpfr_abs(diff, diff, MPFR_RNDN);
                double e = mpfr_get_ld(diff, MPFR_RNDN);
                double lg = (e > 0.0) ? std::log10(e) : -999.0;
                char buf[64];
                snprintf(buf, sizeof buf, "C++,%d,%d,%.6g", p, n, lg);
                append_line(errPath, "language,bits,step,log10_abs_err", buf);
                if (first_bad < 0 && mpfr_cmp(diff, thr) > 0) first_bad = n;
                step_mpfr(x, tmp);
            }
            mpfr_clears(x, tmp, (mpfr_ptr)0);
        }
        append_line(accPath, "language,bits,first_bad_step",
                    "C++," + std::to_string(p) + "," + std::to_string(first_bad));
    }
    mpfr_clears(thr, diff, (mpfr_ptr)0);
    for (mpfr_t& v : ref) mpfr_clear(v);
}

static volatile double sink = 0.0;   // keep timed results alive

static double time_double(long long N) {
    double x = strtod("0.1", nullptr);
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < N; i++) x = 4.0 * x * (1.0 - x);
    auto t1 = std::chrono::steady_clock::now();
    sink += x;
    return std::chrono::duration<double>(t1 - t0).count();
}

static double time_mpfr(mpfr_prec_t bits, long long N) {
    mpfr_t x, tmp;                 // init once, reuse; no alloc inside loop
    mpfr_inits2(bits, x, tmp, (mpfr_ptr)0);
    mpfr_set_str(x, "0.1", 10, MPFR_RNDN);
    auto t0 = std::chrono::steady_clock::now();
    for (long long i = 0; i < N; i++) step_mpfr(x, tmp);
    auto t1 = std::chrono::steady_clock::now();
    sink += mpfr_get_d(x, MPFR_RNDN);
    mpfr_clears(x, tmp, (mpfr_ptr)0);
    return std::chrono::duration<double>(t1 - t0).count();
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "";
    if (mode == "ref") {
        run_reference((argc > 2) ? argv[2] : "reference.csv");
    } else if (mode == "acc") {
        run_accuracy((argc > 2) ? argv[2] : "errors.csv",
                     (argc > 3) ? argv[3] : "accuracy.csv");
    } else if (mode == "probe") {
        long long bits = std::atoll(argv[2]);
        long long N = std::atoll(argv[3]);
        double s = (bits == 53) ? time_double(N) : time_mpfr((mpfr_prec_t)bits, N);
        printf("probe bits=%lld N=%lld seconds=%.6f ns_per_step=%.4f\n",
               bits, N, s, s * 1e9 / (double)N);
    } else if (mode == "speed") {
        long long bits = std::atoll(argv[2]);
        long long N = std::atoll(argv[3]);
        double best = 1e30;
        for (int rep = 0; rep < 3; rep++) {
            double s = (bits == 53) ? time_double(N) : time_mpfr((mpfr_prec_t)bits, N);
            if (s < best) best = s;
        }
        printf("C++,%lld,%lld,%.6f,%.4f\n", bits, N, best, best * 1e9 / (double)N);
    } else {
        fprintf(stderr, "usage: bench ref|acc|probe <bits> <N>|speed <bits> <N>\n");
        return 1;
    }
    double guard = sink;   // read the volatile sink so timed results are used
    (void)guard;
    return 0;
}
