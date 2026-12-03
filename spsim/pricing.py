"""Option pricing: Black-76 and Black-Scholes, with a simple volatility model."""
from dataclasses import dataclass
from math import erf, exp, log, sqrt


def ncdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def black76_call(F: float, K: float, sigma: float, T: float, r: float) -> float:
    """European call on a futures price F (Black, 1976)."""
    if T <= 1e-12:
        return max(F - K, 0.0)
    d1 = (log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt(T))
    return exp(-r * T) * (F * ncdf(d1) - K * ncdf(d1 - sigma * sqrt(T)))


def bs_call(S: float, K: float, sigma: float, T: float, r: float) -> float:
    """European call on a spot price S with no income (Black and Scholes, 1973)."""
    if T <= 1e-12:
        return max(S - K, 0.0)
    d1 = (log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt(T))
    return S * ncdf(d1) - K * exp(-r * T) * ncdf(d1 - sigma * sqrt(T))


@dataclass(frozen=True)
class VolModel:
    """Implied volatility as a function of log-moneyness m = ln(K / F).

    sigma(K) = sigma_atm * max(0.2, 1 + skew * m + curvature * m**2)

    skew < 0 makes out-of-the-money calls cheaper than in-the-money ones (put
    skew); curvature > 0 lifts both wings (a smile). skew = curvature = 0 is a
    flat surface, the paper's base case.
    """
    skew: float = 0.0
    curvature: float = 0.0

    def sigma(self, sigma_atm: float, K: float, F: float) -> float:
        if not (self.skew or self.curvature):
            return sigma_atm
        m = log(K / F)
        return sigma_atm * max(0.2, 1.0 + self.skew * m + self.curvature * m * m)


@dataclass(frozen=True)
class Pricer:
    """Prices a call on BTC through a futures-based route (Black-76).

    The forward is S * exp((r + basis) * T); basis is the futures premium over
    the risk-free rate (0 in the base case).
    """
    vol: VolModel = VolModel()
    basis: float = 0.0
    carry: bool = True   # False: the price passed in is already the forward

    def forward(self, S: float, T: float, r: float) -> float:
        return S * exp((r + self.basis) * T) if self.carry else S

    def call(self, S: float, K: float, sigma_atm: float, T: float, r: float) -> float:
        F = self.forward(S, T, r)
        return black76_call(F, K, self.vol.sigma(sigma_atm, K, F), T, r)
