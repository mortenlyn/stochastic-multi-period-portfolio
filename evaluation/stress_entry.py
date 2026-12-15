import os

os.environ["REGIME_SIM_POOLS"] = "stocks_50"  # read by search_regime_sim at its import

import functools
import pickle

import numpy as np
import pandas as pd

from evaluation import search_regime_sim as rs  # first: it sets the environment evaluation.config reads
from evaluation import backtest, search
from evaluation import compare_tables as ct
from evaluation.config import RISK_FREE
from regime import sim_world

POOL, TREE, MEAN_PATH = "stocks_50", "Regime multi-period", rs.MEAN_PATH
REGIMES, QUANTILES = ("calm", "middle", "stress"), (0.1, 0.25, 0.5, 0.75, 0.9)
WARMUP = rs.DECISIONS.index(rs.FIRST)  # the logs start at this decision
FILE = rs.ROOT.parent / "stress_entry.pkl"


@functools.cache
def collected():
    return pickle.loads((rs.ROOT / "collected.pkl").read_bytes())


@functools.cache
def world():
    return sim_world.prepared(collected()["worlds"][POOL])


@functools.lru_cache(maxsize=2)
def path_of(path):
    return rs.make_path(POOL, int(path), world())  # int: the number is part of the path's seed


def run_of(path, c, model):
    return collected()["runs"][(POOL, c, model, path)]


def entries():
    """Every entry into stress (compare_tables.stress_entries) with each model's net trade there in its own run at the
    lower cost."""
    return pd.DataFrame([{"path": p, "decision": k,
                          **{m: ct.net_trade(run_of(p, rs.COSTS[0], m)).iloc[k] for m in (TREE, MEAN_PATH)}}
                         for p, k in ct.stress_entries(collected(), POOL)])


def pick(table, q):
    """The entry whose net sale by the tree is closest to the q-quantile over the entries; of two equally close, the one
    whose net sale by the mean path is closer to that model's quantile."""
    gap = (table[TREE] - table[TREE].quantile(1 - q)).abs()
    tied = table[gap < gap.min() + 1e-9]
    return tied.loc[(tied[MEAN_PATH] - table[MEAN_PATH].quantile(1 - q)).abs().idxmin()]


def solve(path, k, c, model):
    """Decision k of a path solved by model from the holdings the tree's run had before its trade there. start: the
    regime probabilities on the trade day, which the root's forecast mixes."""
    data, date = path_of(path), rs.DECISIONS[WARMUP + k]
    prices = data["prices"]
    backtest.VOLUME = data["volume"]
    sim_world.STATE.update(world=world(), filtered=data["filtered"])
    h = run_of(path, c, TREE)["log"].iloc[k]["weights_before"][prices.columns].values.astype(float)
    p = search.solve_again(rs.MODELS[model], 0, f"{POOL}_p{path}", prices, date, c, h)
    return {**p, "start": sim_world.at_close(None, backtest.cutoffs(prices, [date])[0], prices)}


def regimes_of(p):
    """The regime each node below the root of a regime tree starts from, read from its impact factor."""
    D, risky = len(p["x"]), np.array(p["assets"]) != RISK_FREE
    daily = np.einsum("kii->ki", world()["cov"])
    gap = np.abs(p["tree"]["factor"][1:D, None, risky] - np.sqrt(daily / (p["start"] @ daily))).max(axis=2)
    assert gap.min(axis=1).max() < 1e-12
    return np.array(REGIMES)[gap.argmin(axis=1)]


def node_table(p):
    """One row per decision node of a plan (the mean path: one per stage). regime: the one the node starts from.
    expected excess: the forecast return of the equal-weight portfolio over the T-bill per month of the stage that
    starts there. return: that portfolio's return on arrival. risky before and net trade: the risky assets held on
    arrival and their planned net purchases, as shares of the node's wealth before its trade."""
    tree, x, risky = p["tree"], p["x"], np.array(p["assets"]) != RISK_FREE
    D, parent, g, prob, equal = len(x), tree["parent"], tree["g"], tree["prob"], risky / risky.sum()
    stage = tree["depth"][:D]
    h = np.r_[p["h"][None], (1 + g[1:D]) * x[parent[1:D]]]
    forecast = np.zeros((D, len(risky)))  # the mean of each node's children
    np.add.at(forecast, parent[1:], (prob[1:] / prob[parent[1:]])[:, None] * g[1:])
    tree_nodes = D > len(tree["months"])
    return pd.DataFrame({"node": np.arange(D), "parent": parent[:D], "stage": stage, "probability": prob[:D],
                         "regime": np.r_[[""], regimes_of(p)] if tree_nodes else "",
                         "expected excess": (forecast @ equal - forecast[:, ~risky].sum(axis=1))
                         / np.diff(np.r_[0, tree["months"]])[stage],
                         "return": g[:D] @ equal, "risky before": h[:, risky].sum(axis=1) / h.sum(axis=1),
                         "net trade": (x - h)[:, risky].sum(axis=1) / h.sum(axis=1)})


if __name__ == "__main__":
    table, plans, seconds = entries(), {}, []
    for q in QUANTILES:
        entry = pick(table, q)  # at the lower cost, so both costs are solved for the same entries
        path, k = int(entry.path), int(entry.decision)
        for c in rs.COSTS:
            p = solve(path, k, c, TREE)
            made = run_of(path, c, TREE)["log"].iloc[k]["weights_after"][p["assets"]].values.astype(float)
            gap = np.abs(p["x"][0] / p["x"][0].sum() - made).max()
            assert p["status"] == "optimal" and gap < 1e-4, f"path {path}, decision {k}: the run's trade is off by {gap:.1e}"
            print(f"path {path}, decision {k}, c = {c:g}: {p['seconds']:.0f} s, weights within {gap:.1e} of the run's", flush=True)
            seconds.append(p["seconds"])
            plans[q, c, "tree"], plans[q, c, "mean path"] = node_table(p), node_table(solve(path, k, c, MEAN_PATH))
    now = pd.DataFrame([{"path": p, "decision": k, "cost": c, "tree": ct.net_trade(run_of(p, c, TREE)).iloc[k],
                         "mean path": node_table(solve(p, k, c, MEAN_PATH))["net trade"][0]}
                        for c in rs.COSTS for p, k in zip(table.path, table.decision)])
    rs.write(FILE, pickle.dumps({"plans": pd.concat(plans, names=["quantile", "cost", "model"]), "entries": now,
                                 "seconds": seconds}))
