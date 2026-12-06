// Python bindings for the C++ Monte Carlo pricer: module pricing._mc_cpp.
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>
#include <tuple>

#include "mc.hpp"

namespace py = pybind11;

namespace {

mc::Method parse_method(const std::string& name) {
    if (name == "plain") return mc::Method::Plain;
    if (name == "antithetic") return mc::Method::Antithetic;
    if (name == "control") return mc::Method::Control;
    throw std::invalid_argument("method must be 'plain', 'antithetic' or 'control', got '" + name + "'.");
}

}  // namespace

PYBIND11_MODULE(_mc_cpp, m) {
    m.doc() = "C++ Monte Carlo pricer for European options (see pricing.monte_carlo_cpp).";
    m.attr("CHUNK_SIZE") = mc::kChunkSize;

    m.def(
        "price",
        [](double S, double K, double T, double r, double sigma, bool is_call, std::uint64_t n_paths,
           const std::string& method, std::uint64_t seed, unsigned n_threads) {
            const mc::Method parsed = parse_method(method);
            mc::Result res;
            {
                py::gil_scoped_release release;
                res = mc::price({S, K, T, r, sigma, is_call}, parsed, n_paths, seed, n_threads);
            }
            return std::make_tuple(res.price, res.std_error, res.n_paths);
        },
        py::arg("S"), py::arg("K"), py::arg("T"), py::arg("r"), py::arg("sigma"), py::arg("is_call"),
        py::arg("n_paths"), py::arg("method"), py::arg("seed"), py::arg("n_threads") = 0,
        "Return (price, std_error, n_paths). n_threads = 0 uses all hardware threads.");
}
