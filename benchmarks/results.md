European call, S = 100, K = 100, T = 1, r = 0.05, σ = 0.25. Closed-form price **12.335999**.

| Method | Setting | Price | Abs. error | Std. error | Time per price |
|---|---|---:|---:|---:|---:|
| Black–Scholes | closed form | 12.335999 | — | — | 52 µs |
| Monte Carlo (plain) | 100,000 paths | 12.304399 | 3.2e-02 | 5.8e-02 | 1.3 ms |
| Monte Carlo (plain) | 1,000,000 paths | 12.333860 | 2.1e-03 | 1.9e-02 | 15.0 ms |
| Monte Carlo (antithetic) | 100,000 paths | 12.334919 | 1.1e-03 | 4.3e-02 | 1.1 ms |
| Monte Carlo (antithetic) | 1,000,000 paths | 12.335932 | 6.6e-05 | 1.4e-02 | 12.3 ms |
| Monte Carlo (control) | 100,000 paths | 12.319130 | 1.7e-02 | 2.2e-02 | 1.9 ms |
| Monte Carlo (control) | 1,000,000 paths | 12.335153 | 8.5e-04 | 7.1e-03 | 24.2 ms |
| Monte Carlo C++ (control) | 1,000,000 paths, 1 thread | 12.334383 | 1.6e-03 | 7.1e-03 | 12.2 ms |
| Monte Carlo C++ (control) | 1,000,000 paths, all threads | 12.334383 | 1.6e-03 | 7.1e-03 | 2.6 ms |
| Crank–Nicolson | 200 × 100 grid | 12.331862 | 4.1e-03 | — | 1.8 ms |
| Crank–Nicolson | 400 × 200 grid | 12.334965 | 1.0e-03 | — | 4.4 ms |
| Crank–Nicolson | 1600 × 800 grid | 12.335934 | 6.5e-05 | — | 31.0 ms |
| PINN | trained once (2.0 min) | 12.331636 | 4.4e-03 | — | 95 µs |

_Timings: best of 5 runs, Python 3.11.5 on arm64. Monte Carlo seed 2026; its error is one random draw, the standard error is the expected size._
