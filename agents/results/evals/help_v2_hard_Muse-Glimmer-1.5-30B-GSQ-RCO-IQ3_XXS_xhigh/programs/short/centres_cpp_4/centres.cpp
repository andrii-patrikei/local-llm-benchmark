#include <algorithm>
#include <complex>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using ComplexLD = std::complex<long double>;

namespace {

const int kPeriod = 12;

ComplexLD evalP(const ComplexLD &c) {
    ComplexLD z(0.0L, 0.0L);
    for (int k = 0; k < kPeriod; ++k) {
        z = z * z + c;
    }
    return z;
}

long double angleDiff(const ComplexLD &a, const ComplexLD &b) {
    const long double sa = std::max(std::fabsl(a.real()), std::fabsl(a.imag()));
    const long double sb = std::max(std::fabsl(b.real()), std::fabsl(b.imag()));
    if (sa == 0.0L || sb == 0.0L) {
        return 0.0L;
    }
    const long double ax = a.real() / sa;
    const long double ay = a.imag() / sa;
    const long double bx = b.real() / sb;
    const long double by = b.imag() / sb;
    return std::atan2(by * ax - bx * ay, bx * ax + by * ay);
}

long double magProxy(const ComplexLD &a) {
    return std::max(std::fabsl(a.real()), std::fabsl(a.imag()));
}

struct Box {
    long double x0;
    long double y0;
    long double x1;
    long double y1;
};

int windingUniform(const Box &box, long double segTarget, bool &bad) {
    const long double width = std::max(box.x1 - box.x0, box.y1 - box.y0);
    long long m = static_cast<long long>(std::ceil(width / segTarget));
    if (m < 32) {
        m = 32;
    }
    if (m > 20000) {
        m = 20000;
    }
    const ComplexLD corners[4] = {
        ComplexLD(box.x0, box.y0),
        ComplexLD(box.x1, box.y0),
        ComplexLD(box.x1, box.y1),
        ComplexLD(box.x0, box.y1)
    };
    long double total = 0.0L;
    long double maxDiff = 0.0L;
    long double minMag = 1e30L;
    bad = false;
    for (int edge = 0; edge < 4; ++edge) {
        const ComplexLD a = corners[edge];
        const ComplexLD b = corners[(edge + 1) % 4];
        ComplexLD prev = evalP(a);
        for (long long i = 1; i <= m; ++i) {
            const long double t = static_cast<long double>(i) / static_cast<long double>(m);
            const ComplexLD c(a.real() + (b.real() - a.real()) * t,
                              a.imag() + (b.imag() - a.imag()) * t);
            const ComplexLD cur = evalP(c);
            const long double d = angleDiff(prev, cur);
            total += d;
            maxDiff = std::max(maxDiff, std::fabsl(d));
            minMag = std::min(minMag, magProxy(cur));
            prev = cur;
        }
    }
    const long double w = total / (2.0L * std::acos(-1.0L));
    const long double nearest = std::round(w);
    if (std::fabsl(w - nearest) > 0.05L) {
        bad = true;
    }
    if (maxDiff > 0.8L) {
        bad = true;
    }
    if (minMag < 1e-12L) {
        bad = true;
    }
    return static_cast<int>(nearest);
}

bool newtonRoot(const ComplexLD &start, ComplexLD &out) {
    ComplexLD c = start;
    for (int iter = 0; iter < 100; ++iter) {
        ComplexLD z(0.0L, 0.0L);
        ComplexLD w(0.0L, 0.0L);
        for (int k = 0; k < kPeriod; ++k) {
            w = 2.0L * z * w + 1.0L;
            z = z * z + c;
        }
        if (std::abs(z) < 1e-19L) {
            out = c;
            return true;
        }
        if (std::abs(w) == 0.0L) {
            return false;
        }
        const ComplexLD step = z / w;
        c -= step;
        if (std::abs(step) < 1e-19L) {
            ComplexLD zz(0.0L, 0.0L);
            for (int k = 0; k < kPeriod; ++k) {
                zz = zz * zz + c;
            }
            if (std::abs(zz) < 1e-12L) {
                out = c;
                return true;
            }
        }
        if (std::abs(c) > 10.0L) {
            return false;
        }
    }
    ComplexLD zz(0.0L, 0.0L);
    for (int k = 0; k < kPeriod; ++k) {
        zz = zz * zz + c;
    }
    if (std::abs(zz) < 1e-12L) {
        out = c;
        return true;
    }
    return false;
}

void splitBox(const Box &box, std::vector<Box> &children) {
    const long double xm = box.x0 + (box.x1 - box.x0) * 0.6L;
    const long double ym = box.y0 + (box.y1 - box.y0) * 0.6L;
    children.push_back(Box{box.x0, box.y0, xm, ym});
    children.push_back(Box{xm, box.y0, box.x1, ym});
    children.push_back(Box{box.x0, ym, xm, box.y1});
    children.push_back(Box{xm, ym, box.x1, box.y1});
}

std::vector<ComplexLD> processBox(const Box &initial, long double leafWidth,
                                  long double segTarget) {
    std::vector<ComplexLD> roots;
    std::vector<Box> stack;
    stack.push_back(initial);
    while (!stack.empty()) {
        const Box box = stack.back();
        stack.pop_back();
        bool bad = false;
        const int w = windingUniform(box, segTarget, bad);
        const long double width = std::max(box.x1 - box.x0, box.y1 - box.y0);
        if (w == 0 && !bad) {
            continue;
        }
        if (w == 1 && !bad && width <= leafWidth) {
            const ComplexLD centre((box.x0 + box.x1) * 0.5L,
                                   (box.y0 + box.y1) * 0.5L);
            ComplexLD out;
            if (newtonRoot(centre, out)) {
                roots.push_back(out);
                continue;
            }
        }
        if (width <= 1e-9L) {
            const long double cx = (box.x0 + box.x1) * 0.5L;
            const long double cy = (box.y0 + box.y1) * 0.5L;
            const long double dx = (box.x1 - box.x0) * 0.25L;
            const long double dy = (box.y1 - box.y0) * 0.25L;
            const ComplexLD starts[5] = {
                ComplexLD(cx, cy),
                ComplexLD(cx + dx, cy),
                ComplexLD(cx - dx, cy),
                ComplexLD(cx, cy + dy),
                ComplexLD(cx, cy - dy)
            };
            for (const ComplexLD &start : starts) {
                ComplexLD out;
                if (newtonRoot(start, out)) {
                    roots.push_back(out);
                }
            }
            continue;
        }
        std::vector<Box> children;
        splitBox(box, children);
        for (const Box &child : children) {
            stack.push_back(child);
        }
    }
    return roots;
}

std::vector<ComplexLD> deduplicate(const std::vector<ComplexLD> &roots) {
    std::vector<ComplexLD> uniq;
    for (const ComplexLD &r : roots) {
        bool dup = false;
        for (const ComplexLD &u : uniq) {
            if (std::abs(r - u) < 1e-9L) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            uniq.push_back(r);
        }
    }
    return uniq;
}

bool isPrimitive(const ComplexLD &c) {
    ComplexLD z(0.0L, 0.0L);
    for (int d = 1; d < kPeriod; ++d) {
        z = z * z + c;
        if (std::abs(z) < 1e-9L) {
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    const long double leafWidths[3] = {1e-5L, 1e-6L, 1e-7L};
    const long double segTargets[3] = {0.0008L, 0.0004L, 0.0002L};
    std::vector<ComplexLD> uniq;
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::vector<Box> parts;
        parts.push_back(Box{-2.5L, -2.5L, 2.5L, 2.5L});
        while (parts.size() < 32) {
            const Box first = parts.front();
            parts.erase(parts.begin());
            std::vector<Box> children;
            splitBox(first, children);
            for (const Box &child : children) {
                parts.push_back(child);
            }
        }
        std::vector<std::vector<ComplexLD>> perPart(parts.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t i = 0; i < parts.size(); ++i) {
            perPart[i] = processBox(parts[i], leafWidths[attempt], segTargets[attempt]);
        }
        std::vector<ComplexLD> all;
        for (const std::vector<ComplexLD> &partRoots : perPart) {
            all.insert(all.end(), partRoots.begin(), partRoots.end());
        }
        uniq = deduplicate(all);
        if (uniq.size() == 2048) {
            break;
        }
    }
    // Polish every root once more from its own value.
    std::vector<ComplexLD> polished;
    polished.reserve(uniq.size());
    for (const ComplexLD &r : uniq) {
        ComplexLD out;
        if (newtonRoot(r, out)) {
            polished.push_back(out);
        } else {
            polished.push_back(r);
        }
    }
    uniq = deduplicate(polished);
    std::vector<ComplexLD> centres;
    for (const ComplexLD &r : uniq) {
        if (isPrimitive(r)) {
            ComplexLD c = r;
            if (std::fabsl(c.imag()) < 1e-12L) {
                c.imag(0.0L);
            }
            centres.push_back(c);
        }
    }
    std::sort(centres.begin(), centres.end(), [](const ComplexLD &a,
                                                 const ComplexLD &b) {
        if (std::fabsl(a.imag() - b.imag()) > 1e-12L) {
            return a.imag() < b.imag();
        }
        return a.real() < b.real();
    });
    int realCount = 0;
    for (const ComplexLD &c : centres) {
        if (c.imag() == 0.0L) {
            ++realCount;
        }
    }
    std::ofstream csv("centres.csv");
    if (!csv) {
        return 1;
    }
    csv << "x,y\n";
    csv << std::fixed << std::setprecision(17);
    for (const ComplexLD &c : centres) {
        csv << c.real() << "," << c.imag() << "\n";
    }
    csv.close();
    std::ofstream json("results.json");
    if (!json) {
        return 1;
    }
    json << "{\"centres\": " << centres.size()
         << ", \"real\": " << realCount << "}\n";
    json.close();
    return 0;
}
