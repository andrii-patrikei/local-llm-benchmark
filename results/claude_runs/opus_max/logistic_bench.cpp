// logistic_bench.cpp
// Accuracy and speed of the logistic map x(n+1) = 4 x(n) (1 - x(n)), x(0) = 0.1
// with double (53 bits) and MPFR (128 and 256 bits). Reference: MPFR 2048 bits.
//
// Writes into the current folder:
//   reference.csv  step,x                              (x: 60 significant digits)
//   errors.csv     language,bits,step,log10_abs_err    (steps 0..400, each run)
//   accuracy.csv   language,bits,first_bad_step        (first |err| > 1e-6)
//   speed.csv      language,bits,N,seconds,ns_per_step
// errors/accuracy/speed are shared with other languages: this program replaces
// only the rows whose language is "C++" and keeps all other rows.
//
// Build: g++ -std=c++17 -O2 -Wall -Wextra -o logistic_bench logistic_bench.cpp -lmpfr -lgmp

#include "logistic_common.hpp"

#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

using namespace lm;

namespace {

const std::string kLang = "C++";

// ---- CSV output -------------------------------------------------------------
// Rewrites `path` as: header, all existing rows of other languages, new rows.
// Creates the file if needed. Stops if the existing header is different.
void upsert_csv(const std::string& path, const std::string& header,
                const std::vector<std::string>& rows) {
    const std::string prefix = kLang + ",";
    std::vector<std::string> keep;
    std::ifstream in(path);
    if (in) {
        std::string line;
        bool first = true;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (first) {
                first = false;
                if (line != header) {
                    std::fprintf(stderr, "%s: unexpected header \"%s\"\n",
                                 path.c_str(), line.c_str());
                    std::exit(1);
                }
                continue;
            }
            if (line.empty() || line.compare(0, prefix.size(), prefix) == 0) continue;
            keep.push_back(line);
        }
    }
    std::ofstream out(path, std::ios::trunc);
    out << header << '\n';
    for (const auto& l : keep) out << l << '\n';
    for (const auto& r : rows) out << r << '\n';
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }
}

std::string fmt_log10(double v) {
    if (std::isinf(v)) return v < 0 ? "-Inf" : "Inf";  // R/Python readable
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

// ---- Accuracy -----------------------------------------------------------------
struct Err {
    double log10_abs;  // log10 |a - r|
    bool above;        // |a - r| > threshold
};

// MPFR computes a - r exactly and rounds once (to 64 bits here), so there is
// no cancellation problem even when a and r agree to many digits.
Err error_vs(mpfr_srcptr a, mpfr_srcptr r, mpfr_srcptr thr) {
    mpfr_t d;
    mpfr_init2(d, 64);
    mpfr_sub(d, a, r, RND);
    mpfr_abs(d, d, RND);
    Err e{};
    e.above = mpfr_cmp(d, thr) > 0;
    if (mpfr_zero_p(d)) {
        e.log10_abs = -INFINITY;
    } else {
        mpfr_log10(d, d, RND);
        e.log10_abs = mpfr_get_d(d, RND);
    }
    mpfr_clear(d);
    return e;
}

struct AccRun {
    int bits = 0;
    std::vector<double> lg;  // log10 |x(n) - ref(n)|, n = 0..kSteps
    int first_bad = -1;      // -1: never above the threshold
};

AccRun evaluate(int bits, const MpfrVec& xs, const MpfrVec& ref, mpfr_srcptr thr) {
    AccRun run;
    run.bits = bits;
    run.lg.resize(kSteps + 1);
    for (int n = 0; n <= kSteps; ++n) {
        const Err e = error_vs(xs[n], ref[n], thr);
        run.lg[n] = e.log10_abs;
        if (e.above && run.first_bad < 0) run.first_bad = n;
    }
    return run;
}

// ---- Speed ------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;

struct Timing {
    double wall = 0;  // seconds, steady_clock
    double cpu = 0;   // seconds, std::clock (process CPU time)
};

Timing make_timing(Clock::time_point w0, Clock::time_point w1, std::clock_t c0,
                   std::clock_t c1) {
    Timing t;
    t.wall = std::chrono::duration<double>(w1 - w0).count();
    t.cpu = static_cast<double>(c1 - c0) / CLOCKS_PER_SEC;
    return t;
}

Timing time_double(long long N, double& x_final) {
    // volatile in/out keeps the compiler from moving the loop out of the timed region
    volatile long long vN = N;
    volatile double vx0 = x0_double();
    const auto w0 = Clock::now();
    const std::clock_t c0 = std::clock();
    volatile double sink = run_double_fast(vx0, vN);
    const std::clock_t c1 = std::clock();
    const auto w1 = Clock::now();
    x_final = sink;
    return make_timing(w0, w1, c0, c1);
}

Timing time_mpfr(int bits, long long N, double& x_final) {
    mpfr_t x, t;  // allocated once, outside the timed loop
    mpfr_init2(x, bits);
    mpfr_init2(t, bits);
    set_x0(x);
    const auto w0 = Clock::now();
    const std::clock_t c0 = std::clock();
    run_mpfr_fast(x, t, N);
    const std::clock_t c1 = std::clock();
    const auto w1 = Clock::now();
    if (mpfr_zero_p(x)) std::printf("  WARNING: orbit reached 0 (MPFR fast path)\n");
    x_final = mpfr_get_d(x, RND);
    mpfr_clear(x);
    mpfr_clear(t);
    return make_timing(w0, w1, c0, c1);
}

Timing time_run(int bits, long long N, double& x_final) {
    return bits == 53 ? time_double(N, x_final) : time_mpfr(bits, N, x_final);
}

long long round_up_2sig(double v) {  // e.g. 3.14e7 -> 3.2e7
    const double mag = std::pow(10.0, std::floor(std::log10(v)) - 1.0);
    return static_cast<long long>(std::ceil(v / mag) * mag);
}

struct SpeedRow {
    int bits = 0;
    long long N = 0;
    double seconds = 0;  // median wall time of 3 runs with N steps
    double ns_per_step = 0;
};

// Start with N = 1e6 and scale N up until one run takes >= 1 s (aim ~2 s);
// then time 3 runs with that N and keep the median.
SpeedRow measure_speed(int bits) {
    long long N = 1000000;
    double xf = 0;
    for (;;) {
        const Timing t = time_run(bits, N, xf);
        std::printf("  calibrate bits=%d N=%lld wall=%.4f s\n", bits, N, t.wall);
        if (t.wall >= 1.0) break;
        double f = 2.0 / std::max(t.wall, 1e-9);
        f = std::min(std::max(f, 2.0), 1000.0);
        N = round_up_2sig(static_cast<double>(N) * f);
    }
    std::vector<double> walls;
    for (int rep = 1; rep <= 3; ++rep) {
        const Timing t = time_run(bits, N, xf);
        walls.push_back(t.wall);
        std::printf("  run %d bits=%d N=%lld wall=%.3f s cpu=%.3f s ns/step=%.3f x_final=%.6f\n",
                    rep, bits, N, t.wall, t.cpu, t.wall / static_cast<double>(N) * 1e9, xf);
        if (t.wall < 1.0 || t.wall > 30.0) std::printf("  WARNING: run outside 1..30 s\n");
    }
    std::sort(walls.begin(), walls.end());
    SpeedRow row;
    row.bits = bits;
    row.N = N;
    row.seconds = walls[1];
    row.ns_per_step = walls[1] / static_cast<double>(N) * 1e9;
    return row;
}

}  // namespace

int main() {
    std::printf("MPFR library %s (header %s), GMP %s\n", mpfr_get_version(),
                MPFR_VERSION_STRING, gmp_version);
    if (std::strcmp(mpfr_get_version(), MPFR_VERSION_STRING) != 0)
        std::printf("WARNING: MPFR header and library versions differ\n");

    // ---- 1. Reference: 2048 bits ------------------------------------------------
    MpfrVec ref(kSteps + 1, kRefBits);
    series_mpfr(ref, kRefBits);
    {
        std::ofstream f("reference.csv", std::ios::trunc);
        f << "step,x\n";
        for (int n = 0; n <= kSteps; ++n) f << n << ',' << fmt60(ref[n]) << '\n';
        if (!f) {
            std::fprintf(stderr, "cannot write reference.csv\n");
            return 1;
        }
    }
    std::printf("reference.csv written (steps 0..%d, %d bits)\n", kSteps, kRefBits);
    for (int n : {0, 1, 2, 3, 4, 400}) mpfr_printf("  ref x(%d) = %.25Re\n", n, ref[n]);

    // ---- 2. Accuracy: double, MPFR 128, MPFR 256 ---------------------------------
    mpfr_t thr;
    mpfr_init2(thr, 64);
    mpfr_set_str(thr, "1e-6", 10, RND);

    std::vector<AccRun> runs;
    {
        const std::vector<double> xd = series_double(kSteps);
        MpfrVec xm(kSteps + 1, 53);
        for (int n = 0; n <= kSteps; ++n) {
            if (mpfr_set_d(xm[n], xd[n], RND) != 0) {  // ternary 0 = exact
                std::fprintf(stderr, "double -> MPFR conversion not exact\n");
                return 1;
            }
        }
        runs.push_back(evaluate(53, xm, ref, thr));
    }
    for (int bits : {128, 256}) {
        MpfrVec xm(kSteps + 1, bits);
        series_mpfr(xm, bits);  // x(0) from the string "0.1" at `bits`
        runs.push_back(evaluate(bits, xm, ref, thr));
    }

    std::vector<std::string> err_rows, acc_rows;
    for (const auto& r : runs) {
        for (int n = 0; n <= kSteps; ++n)
            err_rows.push_back(kLang + "," + std::to_string(r.bits) + "," + std::to_string(n) +
                               "," + fmt_log10(r.lg[n]));
        acc_rows.push_back(kLang + "," + std::to_string(r.bits) + "," +
                           (r.first_bad >= 0 ? std::to_string(r.first_bad) : "NA"));
    }
    upsert_csv("errors.csv", "language,bits,step,log10_abs_err", err_rows);
    upsert_csv("accuracy.csv", "language,bits,first_bad_step", acc_rows);

    std::printf("\nAccuracy (first step with |x(n) - ref(n)| > 1e-6):\n");
    for (const auto& r : runs) {
        std::printf("  bits=%3d first_bad_step=%3d   log10|err| at n=0: %.2f, n=%d: %.2f, n=400: %.2f\n",
                    r.bits, r.first_bad, r.lg[0], std::max(r.first_bad, 0),
                    r.lg[std::max(r.first_bad, 0)], r.lg[kSteps]);
    }
    mpfr_clear(thr);

    // ---- 3. Speed ----------------------------------------------------------------------
    std::printf("\nSpeed:\n");
    std::vector<std::string> speed_rows;
    for (int bits : {53, 128, 256}) {
        const SpeedRow s = measure_speed(bits);
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s,%d,%lld,%.6f,%.4f", kLang.c_str(), s.bits, s.N,
                      s.seconds, s.ns_per_step);
        speed_rows.push_back(buf);
        std::printf("  => bits=%d N=%lld median %.3f s, %.3f ns/step\n", s.bits, s.N, s.seconds,
                    s.ns_per_step);
    }
    upsert_csv("speed.csv", "language,bits,N,seconds,ns_per_step", speed_rows);

    std::printf("\nWrote reference.csv, errors.csv, accuracy.csv, speed.csv\n");
    mpfr_free_cache();
    return 0;
}
