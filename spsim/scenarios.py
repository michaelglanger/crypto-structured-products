"""Static scenarios for Chapters 3, 4 and 6 (worked-example inputs).

N = $100,000, y = 4%, T = 1 year, F = S0 = $75,000, K = $75,000 (at the money), sigma = 50%,
r_f = 4%, Black-76, no fees. Model B buys calls in monthly tranches at the
same strike and expiry, with BTC moving geometrically from S0 to S_T; the
final month's reward is held as cash.
"""
from dataclasses import dataclass, field

from .pricing import Pricer
from .structures import Design, model_a, model_b_static

PROTECTION = (1.0, 0.95, 0.9, 0.85, 0.8)


@dataclass(frozen=True)
class Example:
    N: float = 100_000
    y: float = 0.04
    S0: float = 75_000      # spot = forward in the worked example
    K: float = 75_000
    sigma: float = 0.5
    rf: float = 0.04
    T: float = 1.0
    scenarios: tuple = (("Stress", 30_000), ("Unfavourable", 60_000),
                        ("Moderate", 105_000), ("Optimistic", 150_000))

    @property
    def pricer(self):
        return Pricer(carry=False)   # F is given directly

    def design(self, p, K=None):
        return Design(p=p, moneyness=(K or self.K) / self.S0)

    def call(self, K=None, sigma=None):
        return self.pricer.call(self.S0, K or self.K, sigma or self.sigma, self.T, self.rf)

    def bond(self, p):
        return p * self.N / (1 + self.y) ** self.T

    def note_a(self, p, K=None, sigma=None):
        return model_a(self.pricer, self.design(p, K), self.N, self.S0, self.y,
                       sigma or self.sigma, self.T, self.rf)

    def alpha_a(self, p, K=None, sigma=None):
        return self.note_a(p, K, sigma).btc_covered()

    def value_a(self, p, ST, K=None, sigma=None):
        return self.note_a(p, K, sigma).maturity_value(ST)

    def value_b(self, p, rates, ST, sigma=None):
        s = sigma or self.sigma
        path = [self.S0 * (ST / self.S0) ** (j / 12) for j in range(13)]
        h = model_b_static(self.pricer, self.design(p), self.N, self.S0, path,
                           rates, [s] * 13, [self.rf] * 13, self.T)
        return h.maturity_value(ST)


EX = Example()


def protection_dial(ex=EX):
    """Table tab:protection-dial: B, N - B and N - B as % of N."""
    return [(p, ex.bond(p), ex.N - ex.bond(p), (ex.N - ex.bond(p)) / ex.N) for p in PROTECTION]


def alpha_by_protection(ex=EX):
    """Table tab:alpha-by-protection: budget, alpha, participation."""
    return [(p, ex.N - ex.bond(p), ex.alpha_a(p), ex.alpha_a(p) * ex.S0 / ex.N) for p in PROTECTION]


def strike_choice(ex=EX, p=0.9, strikes=(75_000, 82_500, 90_000, 100_000, 112_500), at=150_000):
    """Table tab:strike-choice: c, alpha, participation, breakeven, payoff at `at`."""
    rows = []
    for K in strikes:
        a = ex.alpha_a(p, K)
        rows.append((K, ex.call(K), a, a * ex.S0 / ex.N, K + (1 - p) * ex.N / a,
                     ex.value_a(p, at, K)))
    return rows


def static_scenarios(ex=EX, p=0.9):
    """Table tab:static-scenarios: Model A, spot BTC, safe asset."""
    return [(name, ST, ex.value_a(p, ST), ex.N * ST / ex.S0, ex.N * (1 + ex.y))
            for name, ST in ex.scenarios]


def protection_sensitivity(ex=EX):
    return [(p, ex.alpha_a(p), [ex.value_a(p, ST) for _, ST in ex.scenarios]) for p in PROTECTION]


def financing_cases(ex=EX):
    y = ex.y
    return {"Model~B, rewards at 4\\%": [y] * 12,
            "Model~B, rewards cut to 2\\% at month 6": [y] * 6 + [0.02] * 6,
            "Model~B, rewards end at month 6": [y] * 6 + [0.0] * 6}


def financing_sensitivity(ex=EX, p=0.9):
    rows = [("Model~A, bond at 4\\%", [ex.value_a(p, ST) for _, ST in ex.scenarios])]
    for label, rates in financing_cases(ex).items():
        rows.append((label, [ex.value_b(p, rates, ST) for _, ST in ex.scenarios]))
    return rows


def volatility_sensitivity(ex=EX, p=0.9, vols=((0.35, "low"), (0.5, "medium"), (0.8, "high"))):
    rows = []
    for s, lab in vols:
        a = ex.alpha_a(p, sigma=s)
        rows.append((s, lab, ex.call(sigma=s), a, a * ex.S0 / ex.N,
                     [ex.value_a(p, ST, sigma=s) for _, ST in ex.scenarios]))
    return rows


def issuer_grid(ex=EX, fees=(0.0, 0.005, 0.01, 0.02), spreads=(0.0, 0.005, 0.01), ps=(1.0, 0.9)):
    """Participation (alpha S0 / N) when the issuer takes an upfront fee f and
    funds the safe leg at y + s instead of y (Chapter 'Issuer economics').
    Returns {(f, s, p): (budget, participation)}; a negative budget gives None."""
    out = {}
    c = ex.call()
    for f in fees:
        for s in spreads:
            for p in ps:
                budget = ex.N - p * ex.N / (1 + ex.y + s) ** ex.T - f * ex.N
                out[(f, s, p)] = (budget, budget / c * ex.S0 / ex.N if budget > 0 else None)
    return out


ROUTES = (("Bitnomial (A.4)", 0.01), ("IBIT options (A.3)", 0.0566), ("CME Micro (A.2)", 0.10))


def self_built(ex=EX, p=0.9, at=120_000, routes=ROUTES):
    """Model A built with whole contracts on each retail route (worked example).
    Unspent budget is added to the bond. Returns rows of
    (route, contract BTC, contracts, BTC covered, premium, unspent, participation, value at `at`)."""
    c, budget = ex.call(), ex.N - ex.bond(p)
    rows = []
    for name, size in routes:
        n = int(budget / (c * size) + 1e-9)
        cost = n * size * c
        unspent = budget - cost
        value = p * ex.N + unspent * (1 + ex.y) ** ex.T + n * size * max(at - ex.K, 0)
        rows.append((name, size, n, n * size, cost, unspent, n * size * ex.S0 / ex.N, value))
    return rows


def model_b_walkthrough(ex=EX, N=100_000, p=0.9, contract=0.01, path=None):
    """Model B month by month with whole contracts; unspent cash carries over.

    BTC follows `path` (13 monthly prices; flat at S0 by default), the reward
    rate equals y, and every tranche buys calls at strike K expiring at T.
    Returns rows (month, reward, cash available, price per contract, contracts
    bought, cumulative contracts) and the final cash held.
    """
    path = path or [ex.S0] * 13
    pr = ex.pricer
    cash, total, rows = (1 - p) * N, 0, []
    for j in range(13):
        reward = 0.0 if j == 0 else p * N * ((1 + ex.y) ** (1 / 12) - 1)
        cash += reward
        tau = ex.T * (1 - j / 12)
        if j < 12:
            price = contract * pr.call(path[j], ex.K, ex.sigma, tau, ex.rf)
            n = int(cash / price + 1e-9)
            cash -= n * price
        else:
            price, n = None, 0
        total += n
        rows.append((j, reward, cash + n * (price or 0), price, n, total))
    return rows, cash


def moderate_path(ex=EX, ST=105_000):
    """BTC rising steadily (geometrically) from S0 to ST over 12 months."""
    return [ex.S0 * (ST / ex.S0) ** (j / 12) for j in range(13)]
