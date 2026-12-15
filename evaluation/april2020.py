import os

os.environ["COMPARE_SET"] = "compare"  # the base comparison's runs and fund; read by search_compare at its import

import pickle

import numpy as np
import pandas as pd

from evaluation.search_compare import CONFIG, ROOT, SEEDS  # first: it sets the environment evaluation.config reads
from evaluation import backtest, search
from evaluation.config import FUND_SIZE, RISK_FREE

POOL, C, DATE, STOCK = "stocks_50", 0.005, pd.Timestamp("2020-04-01"), "NVDA"
FILE = ROOT.parent / "april2020.pkl"


def saved_log(seed):
    """The multi-period run's log from the comparison's collected.pkl."""
    run = pickle.loads((ROOT / "collected.pkl").read_bytes())["runs"][(POOL, C, "Multi-period", seed)]
    return run["log"].set_index(("date", ""))


def engine_wealth(log, prices):
    """The fund's wealth before April's trade relative to its start, which its impact coefficients grow with. The log's
    wealth is rebased after the warm-up, but its impact cost gives it: impact / wealth = W * sum FUND_SIZE * k * dw^2."""
    row = log.loc[DATE]
    k = FUND_SIZE * backtest.impact_rates(prices, backtest.cutoffs(prices, [DATE])[0])
    kept = row[("wealth after costs", "")] / row[("wealth before", "")]
    traded = (row["weights_after"][prices.columns] * kept - row["weights_before"][prices.columns]).values.astype(float)
    return float(row[("impact", "")] / row[("wealth before", "")] / (k * traded ** 2).sum())


def node_table(p):
    """One row per decision node of a plan (search.solve_again): the annualised volatility over the stage that starts
    there of the equal-weight portfolio of the risky assets and of STOCK, and the planned trade in STOCK as a share of
    the position the node inherits."""
    tree, x, risky, i = p["tree"], p["x"], np.array(p["assets"]) != RISK_FREE, p["assets"].index(STOCK)
    D, equal = len(x), risky / risky.sum()
    parent, stage = tree["parent"][:D], tree["depth"][:D]
    held = np.r_[p["h"][i], (1 + tree["g"][1:D, i]) * x[parent[1:], i]]
    year = 12 / np.diff(np.r_[0, tree["months"]])[stage]
    return pd.DataFrame({"node": np.arange(D), "parent": parent, "stage": stage, "probability": tree["prob"][:D],
                         "volatility": np.sqrt(year * np.einsum("i,mij,j->m", equal, tree["Sigma"], equal)),
                         "stock volatility": np.sqrt(year * tree["Sigma"][:, i, i]), "stock trade": x[:, i] / held - 1})


def solved(seed):
    """The April plan of one seed, solved again from the holdings the run had before its trade."""
    prices, log = backtest.pool_prices(POOL), saved_log(seed)
    row = log.loc[DATE]
    h = row["weights_before"][prices.columns].values.astype(float)
    p = search.solve_again(CONFIG, seed, POOL, prices, DATE, C, h, engine_wealth(log, prices))
    gap = np.abs(p["x"][0] / p["x"][0].sum() - row["weights_after"][p["assets"]].values.astype(float)).max()
    assert p["status"] == "optimal" and gap < 1e-4, f"seed {seed}: {p['status']}, the run's trade is off by {gap:.1e}"
    print(f"seed {seed}: solved in {p['seconds']:.0f} s, weights within {gap:.1e} of the run's", flush=True)
    return p


if __name__ == "__main__":
    plans = {seed: solved(seed) for seed in SEEDS}
    FILE.write_bytes(pickle.dumps({"nodes": pd.concat({s: node_table(p) for s, p in plans.items()}, names=["seed"]),
                                   "seconds": [p["seconds"] for p in plans.values()]}))
