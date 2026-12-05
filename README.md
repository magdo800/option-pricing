# option-pricing

Prices European options four ways and checks that they agree:

| Method | Status |
|---|---|
| Black–Scholes closed form (price + Greeks) | done |
| Monte Carlo (antithetic, control variate) | planned |
| Crank–Nicolson finite differences | planned |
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

All functions accept NumPy arrays and broadcast over their inputs.

### Conventions
- `T` is time to expiry in years; `r` and `sigma` are annualised and continuously compounded.
- **Vega** and **rho** are per unit change (multiply by 0.01 for "per 1%").
- **Theta** is per year, as the change in value as calendar time passes (divide by 365 for per day).
