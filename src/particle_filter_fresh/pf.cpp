// (c) C++ bootstrap particle filter (CPU, single thread). Build at -O0..-O3.
// Reads ground truth and shared random numbers from data/*.bin (see generate.py).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#ifndef REAL
#define REAL float
#endif
using real = REAL;  // working precision: -DREAL=double for float64

constexpr real A = 0.9, Q = 1.0, R = 0.5, P0 = 1.0;
constexpr int T = 100, N = 1024, REPS = 200, WARMUP = 10;

// data/*.bin are float32; upcast to real on load
static std::vector<real> read_bin(const std::string& path, size_t n) {
    std::vector<float> v(n);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f || std::fread(v.data(), sizeof(float), n, f) != n) { std::perror(path.c_str()); std::exit(1); }
    std::fclose(f);
    return std::vector<real>(v.begin(), v.end());
}

double pf(const real* y, const real* e0, const real* eps, const real* u) {
    const real sq = std::sqrt(Q), sp = std::sqrt(P0);
    const real log_norm = real(-0.5 * std::log(2.0 * M_PI * R));
    const double log_n = std::log(double(N));
    std::vector<real> x(N), xn(N), logw(N), cdf(N);
    for (int i = 0; i < N; ++i) x[i] = sp * e0[i];
    double logZ = 0.0;
    for (int t = 0; t < T; ++t) {
        const real* e = eps + size_t(t) * N;
        real m = -INFINITY;
        for (int i = 0; i < N; ++i) {
            x[i] = A * x[i] + sq * e[i];
            real d = y[t] - x[i];
            logw[i] = real(-0.5) * d * d / R + log_norm;
            m = std::max(m, logw[i]);
        }
        real c = 0;
        for (int i = 0; i < N; ++i) { c += std::exp(logw[i] - m); cdf[i] = c; }
        logZ += double(m) + std::log(double(c)) - log_n;
        const real scale = c / real(N);
        // targets are increasing, so one merge pass == searchsorted(side='left')
        int j = 0;
        for (int i = 0; i < N; ++i) {
            const real target = (real(i) + u[t]) * scale;
            while (j < N - 1 && cdf[j] < target) ++j;
            xn[i] = x[j];
        }
        std::swap(x, xn);
    }
    return logZ;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s data_dir out.csv\n", argv[0]); return 1; }
    const std::string d = argv[1];
    auto y = read_bin(d + "/y.bin", T), e0 = read_bin(d + "/e0.bin", N);
    auto eps = read_bin(d + "/eps.bin", size_t(T) * N), u = read_bin(d + "/u.bin", T);
    FILE* out = std::fopen(argv[2], "w");
    std::fprintf(out, "time_s,logZ\n");
    for (int rep = 0; rep < WARMUP + REPS; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        double lz = pf(y.data(), e0.data(), eps.data(), u.data());
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rep >= WARMUP) std::fprintf(out, "%.9g,%.9g\n", dt, lz);
    }
    std::fclose(out);
}
