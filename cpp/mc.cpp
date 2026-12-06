#include "mc.hpp"

#include "normal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mc {
namespace {

constexpr std::size_t kBlock = 256;  // normals drawn ahead of the pricing loop

// Sample count, means and centred (co-)moments of the samples y and the control x.
// Merging two of these is exact (Chan, Golub & LeVeque), so chunks computed on
// different threads combine into the same numbers as one long pass.
struct Moments {
    double n = 0.0;
    double mean_y = 0.0, mean_x = 0.0;
    double c_yy = 0.0, c_xx = 0.0, c_xy = 0.0;

    void merge(const Moments& o) {
        if (o.n == 0.0) return;
        if (n == 0.0) { *this = o; return; }
        const double total = n + o.n;
        const double dy = o.mean_y - mean_y;
        const double dx = o.mean_x - mean_x;
        const double w = n * o.n / total;
        c_yy += o.c_yy + dy * dy * w;
        c_xx += o.c_xx + dx * dx * w;
        c_xy += o.c_xy + dx * dy * w;
        mean_y += dy * o.n / total;
        mean_x += dx * o.n / total;
        n = total;
    }
};

// Raw sums inside one chunk, shifted by constants close to the means so that
// converting to centred moments does not lose precision to cancellation.
struct ShiftedSums {
    double ky, kx;
    double n = 0.0, sy = 0.0, sx = 0.0, syy = 0.0, sxx = 0.0, sxy = 0.0;

    void add(double y, double x) {
        const double dy = y - ky, dx = x - kx;
        n += 1.0;
        sy += dy;
        sx += dx;
        syy += dy * dy;
        sxx += dx * dx;
        sxy += dx * dy;
    }

    Moments moments() const {
        Moments m;
        m.n = n;
        m.mean_y = ky + sy / n;
        m.mean_x = kx + sx / n;
        m.c_yy = syy - sy * sy / n;
        m.c_xx = sxx - sx * sx / n;
        m.c_xy = sxy - sx * sy / n;
        return m;
    }
};

void validate(const Params& p, std::uint64_t n_paths) {
    if (!(p.S > 0.0) || !(p.K > 0.0)) throw std::invalid_argument("S and K must be positive.");
    if (!(p.T >= 0.0) || !(p.sigma >= 0.0)) throw std::invalid_argument("T and sigma must be non-negative.");
    if (!std::isfinite(p.r)) throw std::invalid_argument("r must be finite.");
    if (n_paths < 2) throw std::invalid_argument("n_paths must be at least 2.");
}

// Simulate one chunk of `count` samples (pairs, for antithetic).
Moments run_chunk(const Params& p, Method method, std::uint64_t count, std::uint64_t seed,
                  std::uint64_t chunk) {
    std::seed_seq seq{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32),
                      static_cast<std::uint32_t>(chunk), static_cast<std::uint32_t>(chunk >> 32)};
    std::mt19937_64 rng(seq);
    const ZigguratNormal normal;

    const double discount = std::exp(-p.r * p.T);
    const double drift = (p.r - 0.5 * p.sigma * p.sigma) * p.T;
    const double vol = p.sigma * std::sqrt(p.T);
    const double K = p.K;
    const double sign = p.is_call ? 1.0 : -1.0;  // payoff = max(sign (S_T - K), 0)
    const auto discounted_payoff = [&](double S_T) {
        return discount * std::max(sign * (S_T - K), 0.0);
    };

    // Shift y by the payoff of the median path, x by its known mean S.
    ShiftedSums sums{discounted_payoff(p.S * std::exp(drift)), p.S};

    // Draw normals a block at a time, then price the block. Keeping the serial
    // generator out of the exp/payoff loop lets the CPU overlap the exp calls
    // (about 1.4x faster than interleaving them; same samples either way).
    std::array<double, kBlock> z;
    for (std::uint64_t start = 0; start < count; start += kBlock) {
        const std::size_t nb = static_cast<std::size_t>(std::min<std::uint64_t>(kBlock, count - start));
        for (std::size_t j = 0; j < nb; ++j) z[j] = normal(rng);

        switch (method) {
            case Method::Plain:
                for (std::size_t j = 0; j < nb; ++j) {
                    sums.add(discounted_payoff(p.S * std::exp(drift + vol * z[j])), p.S);
                }
                break;
            case Method::Antithetic:
                for (std::size_t j = 0; j < nb; ++j) {
                    const double y = 0.5 * (discounted_payoff(p.S * std::exp(drift + vol * z[j])) +
                                            discounted_payoff(p.S * std::exp(drift - vol * z[j])));
                    sums.add(y, p.S);
                }
                break;
            case Method::Control:
                for (std::size_t j = 0; j < nb; ++j) {
                    const double S_T = p.S * std::exp(drift + vol * z[j]);
                    sums.add(discounted_payoff(S_T), discount * S_T);
                }
                break;
        }
    }
    return sums.moments();
}

}  // namespace

Result price(const Params& p, Method method, std::uint64_t n_paths, std::uint64_t seed,
             unsigned n_threads) {
    validate(p, n_paths);

    const std::uint64_t samples = method == Method::Antithetic ? n_paths / 2 : n_paths;
    const std::uint64_t n_chunks = (samples + kChunkSize - 1) / kChunkSize;

    if (n_threads == 0) n_threads = std::max(1u, std::thread::hardware_concurrency());
    n_threads = static_cast<unsigned>(std::min<std::uint64_t>(n_threads, n_chunks));

    std::vector<Moments> chunk_moments(n_chunks);
    std::atomic<std::uint64_t> next{0};
    const auto worker = [&] {
        for (std::uint64_t c = next++; c < n_chunks; c = next++) {
            const std::uint64_t count = std::min(kChunkSize, samples - c * kChunkSize);
            chunk_moments[c] = run_chunk(p, method, count, seed, c);
        }
    };

    if (n_threads == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    // Merge in chunk order, so the result does not depend on the thread count.
    Moments total;
    for (const auto& m : chunk_moments) total.merge(m);

    const double n = total.n;
    double estimate = total.mean_y;
    double variance = total.c_yy / (n - 1.0);  // sample variance of y
    if (method == Method::Control) {
        // y - b (x - S) with b = Cov(y, x) / Var(x) estimated from the same samples.
        const double b = total.c_xx > 0.0 ? total.c_xy / total.c_xx : 0.0;
        estimate = total.mean_y - b * (total.mean_x - p.S);
        variance = (total.c_yy - 2.0 * b * total.c_xy + b * b * total.c_xx) / (n - 1.0);
    }
    variance = std::max(variance, 0.0);

    const std::uint64_t used = method == Method::Antithetic ? 2 * samples : samples;
    return {estimate, std::sqrt(variance / n), used};
}

}  // namespace mc
