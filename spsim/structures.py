"""The capital-protected structures: Model A (bond + call) and Model B
(stablecoin at par + calls bought in tranches). Positions are lists of call
legs, so vanilla calls, call spreads and resetting strikes share one engine."""
from dataclasses import dataclass, field
from math import floor

from .pricing import Pricer

# Model B: a reward whose call would cost less than this share of the BTC price
# at issue is kept as cash. Such far out-of-the-money calls are illiquid and a
# single flat volatility underprices them. Shared by the backtest, the
# scenarios and the simulation.
MIN_PRICE = 1e-4


@dataclass
class Leg:
    qty: float        # BTC covered
    K: float          # long strike
    K2: float | None = None   # short strike for a call spread

    def payoff(self, S: float) -> float:
        long = max(S - self.K, 0.0)
        short = max(S - self.K2, 0.0) if self.K2 else 0.0
        return self.qty * (long - short)

    def value(self, pricer: Pricer, S, sigma, tau, r) -> float:
        v = pricer.call(S, self.K, sigma, tau, r)
        if self.K2:
            v -= pricer.call(S, self.K2, sigma, tau, r)
        return self.qty * v


@dataclass
class Design:
    p: float = 0.9                 # protection level
    moneyness: float = 1.0         # K = moneyness * S at purchase (or at inception)
    spread: float | None = None    # K2 = spread * S at inception, None for vanilla
    contract_btc: float | None = None   # whole contracts of this size; None = fractional
    b_strike: str = "fixed"        # Model B: "fixed" (K set at inception) or "reset"

    def strikes(self, S_ref: float):
        K = self.moneyness * S_ref
        return K, (self.spread * S_ref if self.spread else None)


def unit_cost(pricer, design, S, K, K2, sigma, tau, r):
    c = pricer.call(S, K, sigma, tau, r)
    return c - pricer.call(S, K2, sigma, tau, r) if K2 else c


def buy(pricer, design, budget, S, K, K2, sigma, tau, r):
    """Spend budget on calls; returns (leg, unspent cash)."""
    u = unit_cost(pricer, design, S, K, K2, sigma, tau, r)
    if u <= 0.0:                   # a call with no value cannot be bought: keep the cash
        return Leg(0.0, K, K2), budget
    qty = budget / u
    if design.contract_btc:
        qty = floor(qty / design.contract_btc + 1e-9) * design.contract_btc
    return Leg(qty, K, K2), budget - qty * u


@dataclass
class Holding:
    floor: float                 # amount repaid by the safe leg at maturity
    legs: list = field(default_factory=list)
    cash: float = 0.0

    def maturity_value(self, S_T: float) -> float:
        return self.floor + self.cash + sum(l.payoff(S_T) for l in self.legs)

    def btc_covered(self) -> float:
        return sum(l.qty for l in self.legs)


def model_a(pricer, design, N, S0, y, sigma, T=1.0, r=None):
    """Model A: zero-coupon bond at yield y; calls bought at inception."""
    r = y if r is None else r
    B = design.p * N / (1 + y) ** T
    K, K2 = design.strikes(S0)
    leg, cash = buy(pricer, design, N - B, S0, K, K2, sigma, T, r)
    return Holding(design.p * N, [leg], cash * (1 + y) ** T)


def model_b_initial(pricer, design, N, S0, sigma, T, r):
    """Model B at inception: stablecoin at par, unprotected share in calls."""
    K, K2 = design.strikes(S0)
    h = Holding(design.p * N)
    if design.p < 1:
        leg, cash = buy(pricer, design, (1 - design.p) * N, S0, K, K2, sigma, T, r)
        h.legs.append(leg)
        h.cash += cash
    return h, K, K2


def model_b_tranche(h, pricer, design, reward, S, K0, K20, sigma, tau, r):
    """Spend one reward payment; the final payment (tau = 0) is kept as cash."""
    if tau <= 1e-9:
        h.cash += reward
        return
    if design.b_strike == "reset":
        K, K2 = design.strikes(S)
    else:
        K, K2 = K0, K20
    S0 = K0 / design.moneyness
    if unit_cost(pricer, design, S, K, K2, sigma, tau, r) < MIN_PRICE * S0:
        h.cash += reward
        return
    leg, cash = buy(pricer, design, reward, S, K, K2, sigma, tau, r)
    h.legs.append(leg)
    h.cash += cash


def model_b_static(pricer, design, N, S0, path, rates, sigma_path, r_path, T=1.0):
    """Model B along a given monthly path: path[j], rates[j], j = 0..12."""
    h, K0, K20 = model_b_initial(pricer, design, N, S0, sigma_path[0], T, r_path[0])
    for j in range(1, 13):
        reward = design.p * N * ((1 + rates[j - 1]) ** (1 / 12) - 1)
        model_b_tranche(h, pricer, design, reward, path[j], K0, K20, sigma_path[j],
                        T * (1 - j / 12), r_path[j])
    return h
