# option-pricing

Prices European options four ways and checks that they agree:

| Method | Status |
|---|---|
| Black–Scholes closed form (price + Greeks) | done |
| Monte Carlo (antithetic, control variate) | done |
| Crank–Nicolson finite differences (Rannacher smoothing) | done |
| Physics-informed neural network | planned |

## Install and test

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

```python
from pricing.black_scholes import price, delta

price(S=42, K=40, T=0.5, r=0.10, sigma=0.20, option_type="call")  # 4.7594
delta(S=42, K=40, T=0.5, r=0.10, sigma=0.20, option_type="put")   # -0.2209
```

All Black–Scholes functions accept NumPy arrays and broadcast over their inputs.

```python
from pricing import monte_carlo as mc

res = mc.price(S=42, K=40, T=0.5, r=0.10, sigma=0.20, n_paths=200_000, method="control", seed=1)
res.price, res.std_error, (res.ci_low, res.ci_high)
```

`method` is `"plain"`, `"antithetic"` or `"control"` (control variate on the discounted stock price).

```python
from pricing import finite_difference as fd

res = fd.solve(S=42, K=40, T=0.5, r=0.10, sigma=0.20, option_type="call", n_space=400, n_time=200)
res.price, res.delta, res.gamma, res.theta
```

The PDE is solved on a uniform log-price grid centred on the strike (so K is a node),
with Crank–Nicolson time-stepping and two Rannacher (fully implicit) start-up steps.

## Monte Carlo convergence

Error falls as N^(-1/2) for every estimator; variance reduction lowers the constant
(here the control variate is ~2.5x more accurate than plain MC at the same N).
Regenerate with `python benchmarks/mc_convergence.py`.

![Monte Carlo convergence](benchmarks/figures/mc_convergence.png)

### Conventions
- `T` is time to expiry in years; `r` and `sigma` are annualised and continuously compounded.
- **Vega** and **rho** are per unit change (multiply by 0.01 for "per 1%").
- **Theta** is per year, as the change in value as calendar time passes (divide by 365 for per day).

## Finite-difference convergence

Refining space and time together gives clean second-order convergence (error ratio 4.00
per halving). Without Rannacher smoothing, large time steps let the payoff kink at the
strike produce wildly wrong gammas; two implicit start-up steps remove the problem.
Regenerate with `python benchmarks/fd_convergence.py`.

![Finite-difference convergence](benchmarks/figures/fd_convergence.png)
