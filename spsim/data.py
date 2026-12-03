"""Market data: download, cache and load.

Sources: Bitstamp daily BTC/USD closes; FRED DGS1 (1-year Treasury) and DTB3
(3-month T-bill); Deribit DVOL (30-day BTC implied volatility, 2021 onward).
Implied volatility before DVOL is 90-day realised volatility scaled by the
median DVOL/realised ratio.
"""
import json
import time
import urllib.request
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

YEAR = 365
FILES = {
    "btc": "btc_usd_bitstamp_daily.csv",
    "DGS1": "fred_DGS1.csv",
    "DTB3": "fred_DTB3.csv",
    "dvol": "deribit_dvol_btc_daily.csv",
}


def _get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read()


def fetch(data_dir="data"):
    """Download all series into data_dir (overwrites the cache)."""
    out = Path(data_dir)
    out.mkdir(exist_ok=True)
    rows, start = [], 1388534400  # 2014-01-01
    while True:
        d = json.loads(_get("https://www.bitstamp.net/api/v2/ohlc/btcusd/"
                            f"?step=86400&limit=1000&start={start}"))["data"]["ohlc"]
        if not d:
            break
        rows += d
        if len(d) < 1000:
            break
        start = int(d[-1]["timestamp"]) + 86400
        time.sleep(0.5)
    btc = pd.DataFrame(rows)
    btc["date"] = pd.to_datetime(btc["timestamp"].astype(int), unit="s").dt.date
    btc = btc[["date", "close"]].drop_duplicates("date").astype({"close": float})
    btc.to_csv(out / FILES["btc"], index=False)
    for sid in ("DGS1", "DTB3"):
        (out / FILES[sid]).write_bytes(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"))
    end, dv = int(time.time() * 1000), []
    while True:
        res = json.loads(_get(
            "https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC"
            f"&start_timestamp=1609459200000&end_timestamp={end}&resolution=1D"))["result"]
        dv += res["data"]
        if not res.get("continuation"):
            break
        end = res["continuation"]
        time.sleep(0.3)
    dvol = pd.DataFrame(dv, columns=["ts", "open", "high", "low", "close"])
    dvol["date"] = pd.to_datetime(dvol["ts"], unit="ms").dt.date
    dvol[["date", "close"]].drop_duplicates("date").sort_values("date").to_csv(
        out / FILES["dvol"], index=False)


@dataclass
class Market:
    frame: pd.DataFrame     # columns S, y (DGS1), rb (DTB3), sig, rv, dvol
    ratio: float            # median DVOL / realised volatility

    def with_proxy_vol(self, mult: float) -> "Market":
        """Scale the pre-DVOL volatility proxy (a sensitivity)."""
        f = self.frame.copy()
        f.loc[f["dvol"].isna(), "sig"] *= mult
        return Market(f, self.ratio)


# Period over which the DVOL / realised-volatility ratio is measured. Fixed so
# that refreshing the data does not change the backtest's pre-2021 proxy.
RATIO_PERIOD = ("2021-03-24", "2026-10-23")


def load(data_dir="data", ratio_period=RATIO_PERIOD) -> Market:
    d = Path(data_dir)
    btc = pd.read_csv(d / FILES["btc"], parse_dates=["date"]).set_index("date")["close"]
    idx = pd.date_range(btc.index[0], btc.index[-1], freq="D")
    btc = btc.reindex(idx).ffill()

    def fred(sid):
        f = pd.read_csv(d / FILES[sid], parse_dates=["observation_date"])
        f = pd.to_numeric(f.set_index("observation_date")[sid], errors="coerce") / 100
        return f.reindex(idx).ffill().bfill()

    dvol = pd.read_csv(d / FILES["dvol"], parse_dates=["date"]).set_index("date")["close"] / 100
    dvol = dvol.reindex(idx)
    rv = np.log(btc).diff().rolling(90).std() * sqrt(YEAR)
    ratio = (dvol / rv).loc[ratio_period[0]:ratio_period[1]].dropna().median()
    frame = pd.DataFrame({"S": btc, "y": fred("DGS1"), "rb": fred("DTB3"),
                          "sig": dvol.fillna(rv * ratio), "rv": rv, "dvol": dvol})
    return Market(frame, float(ratio))
