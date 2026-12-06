// Monte Carlo pricing of European options under Black–Scholes dynamics, in C++.
//
// Mirrors pricing/monte_carlo.py: exact sampling of the terminal price
//     S_T = S exp((r - sigma^2/2) T + sigma sqrt(T) Z),  Z ~ N(0, 1),
// with plain, antithetic and control-variate estimators. Normals come from a
// ziggurat sampler (normal.hpp) driven by std::mt19937_64. Paths are split into
// fixed-size chunks, each with its own generator seeded from (seed, chunk), so a
// given seed gives the same answer for any number of threads.
#pragma once

#include <cstdint>

namespace mc {

enum class Method { Plain, Antithetic, Control };

struct Params {
    double S;
    double K;
    double T;
    double r;
    double sigma;
    bool is_call;
};

struct Result {
    double price;
    double std_error;
    std::uint64_t n_paths;  // simulated terminal prices (antithetic pairs count twice)
};

// Paths per chunk: the unit of work handed to a thread and of seeding.
constexpr std::uint64_t kChunkSize = 1u << 16;

// Throws std::invalid_argument on bad input. n_threads = 0 uses all hardware threads.
Result price(const Params& p, Method method, std::uint64_t n_paths, std::uint64_t seed,
             unsigned n_threads = 0);

}  // namespace mc
