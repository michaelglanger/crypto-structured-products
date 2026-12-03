"""Command line: python -m spsim {fetch,backtest,montecarlo,tables,figures,all}."""
import argparse
import os
import time

from . import backtest, report, simulation, strike_study
from .config import load_config
from .data import fetch, load


def main(argv=None):
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1767225600")  # reproducible PDFs (no timestamp churn)
    ap = argparse.ArgumentParser(prog="spsim", description=__doc__)
    ap.add_argument("command", choices=["fetch", "backtest", "montecarlo", "tables", "figures", "all"])
    ap.add_argument("--config", help="YAML file (default config/base.yaml)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    t = time.time()
    if a.command == "fetch":
        fetch(cfg["data_dir"])
    if a.command in ("backtest", "all"):
        backtest.run(cfg)
    if a.command in ("montecarlo", "all"):
        simulation.run(cfg, load(cfg["data_dir"]))
    if a.command in ("backtest", "all"):
        strike_study.run(cfg)
    if a.command in ("tables", "all", "backtest", "montecarlo"):
        report.write_static(cfg["tables_dir"])
        report.write_backtest(cfg["tables_dir"], cfg["results_dir"], cfg["drawdown_windows"], cfg["data_dir"])
        report.write_montecarlo(cfg["tables_dir"], cfg["results_dir"])
        strike_study.write_table(cfg["tables_dir"], cfg["results_dir"])
    if a.command in ("figures", "all"):
        from .figures import backtest as fb, episode, montecarlo as fm, overview, payoff, primer, scenario, strike
        kw = dict(out=cfg["images_dir"], results=cfg["results_dir"], data=cfg["data_dir"])
        for f in (overview, payoff, primer, scenario, fb, fm, episode, strike):
            f.main(**kw)
    print(f"spsim {a.command}: done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
