// Standard normal sampler: the ziggurat method of Marsaglia & Tsang (2000), 256 layers.
//
// The density is covered by 256 horizontal strips of equal area. One 64-bit draw
// picks a strip (8 bits), a sign (1 bit) and a position (52 bits); about 99% of
// draws land inside a strip's rectangle and are accepted with one multiply and
// one compare. The rest fall in a wedge (accept/reject against the density) or,
// for the bottom strip, in the tail beyond R (Marsaglia's exponential method).
// std::normal_distribution in libc++ uses the polar method, which needs a log
// and a sqrt per pair plus rejections, and is about twice as slow.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace mc {

class ZigguratNormal {
public:
    ZigguratNormal() : t_(tables()) {}

    // Fast path only, so that it inlines into the caller's loop; the rare
    // wedge and tail cases go to an out-of-line function.
    template <class URNG>
    inline double operator()(URNG& rng) const {
        const std::uint64_t u = rng();
        const unsigned i = static_cast<unsigned>(u & 0xff);
        const std::uint64_t m = (u >> 9) & kMantissaMask;
        if (m < t_.k[i]) {  // inside the rectangle
            const double x = static_cast<double>(m) * t_.w[i];
            return (u >> 8) & 1u ? -x : x;
        }
        return slow(rng, u);
    }

private:
    static constexpr double kR = 3.6541528853610088;      // start of the tail
    static constexpr double kV = 4.92867323399e-3;        // area of each strip
    static constexpr double kScale = 4503599627370496.0;  // 2^52
    static constexpr std::uint64_t kMantissaMask = (std::uint64_t{1} << 52) - 1;

    struct Tables {
        std::array<std::uint64_t, 256> k{};  // acceptance thresholds, scaled by 2^52
        std::array<double, 256> w{};         // strip widths, divided by 2^52
        std::array<double, 256> f{};         // density at each strip's right edge
    };

    const Tables& t_;

    // Draw u missed its rectangle: try the wedge or the tail, else draw again.
    template <class URNG>
    [[gnu::noinline]] double slow(URNG& rng, std::uint64_t u) const {
        for (;;) {
            const unsigned i = static_cast<unsigned>(u & 0xff);
            const bool negative = (u >> 8) & 1u;
            const std::uint64_t m = (u >> 9) & kMantissaMask;
            const double x = static_cast<double>(m) * t_.w[i];
            if (m < t_.k[i]) return negative ? -x : x;  // inside the rectangle

            if (i == 0) {  // tail beyond R
                double xt, yt;
                do {
                    xt = -std::log(uniform(rng)) / kR;
                    yt = -std::log(uniform(rng));
                } while (yt + yt < xt * xt);
                return negative ? -(kR + xt) : kR + xt;
            }
            // Wedge between the rectangle and the density curve.
            if (t_.f[i] + uniform(rng) * (t_.f[i - 1] - t_.f[i]) < std::exp(-0.5 * x * x)) {
                return negative ? -x : x;
            }
            u = rng();
        }
    }

    // Uniform on (0, 1), never exactly 0, so log() is safe.
    template <class URNG>
    static double uniform(URNG& rng) {
        return (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53;
    }

    static const Tables& tables() {
        static const Tables t = build();  // thread-safe one-off initialisation
        return t;
    }

    static Tables build() {
        Tables t;
        double dn = kR, tn = kR;
        const double q = kV / std::exp(-0.5 * dn * dn);  // width of the bottom strip incl. tail
        t.k[0] = static_cast<std::uint64_t>((dn / q) * kScale);
        t.k[1] = 0;
        t.w[0] = q / kScale;
        t.w[255] = dn / kScale;
        t.f[0] = 1.0;
        t.f[255] = std::exp(-0.5 * dn * dn);
        for (int i = 254; i >= 1; --i) {
            dn = std::sqrt(-2.0 * std::log(kV / dn + std::exp(-0.5 * dn * dn)));
            t.k[i + 1] = static_cast<std::uint64_t>((dn / tn) * kScale);
            tn = dn;
            t.f[i] = std::exp(-0.5 * dn * dn);
            t.w[i] = dn / kScale;
        }
        return t;
    }
};

}  // namespace mc
