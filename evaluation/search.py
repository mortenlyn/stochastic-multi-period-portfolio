import os

# defaults, set before evaluation.config reads them; search_compare and search_regime_sim set their own
for _name, _value in dict(FUND_SIZE="1e10", FUND_CONSTANT="1", WARMUP_QUARTERS="3", MAX_SHARE="0.2",
                          PRICE_END="2025-12-31", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                          OPENBLAS_NUM_THREADS="1").items():
    os.environ.setdefault(_name, _value)

import hashlib
import pickle
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import backtest
from evaluation.config import PRICE_END, WARMUP_QUARTERS
from models import tree_model
from regime import sim_world
from scenario_generation import fhs, states

assert PRICE_END <= "2025-12-31", "the 2026 months stay unread"

ROOT = Path(__file__).resolve().parents[1] / "data" / os.environ.get("SEARCH_ROOT", "search")
# one file per run in RUNS, named by key_of (a hash of the config dict, pool, cost, seed, start and PRICE_END): a config
# key is never renamed or dropped, or the existing runs are no longer found. Config keys: mean (estimate), lam (risk
# aversion), branching, stages, cost_weight, payout, tree and forecast (names in TREES and FORECASTS); cvar and dominance
# are unused.
RUNS, INPUTS = ROOT / "runs", ROOT / "inputs"
# a config's "forecast" and "tree": FORECASTS[name](inputs, close, prices) is passed to TREES[name], which replaces fhs.tree
FORECASTS = {"regime world": sim_world.at_close, "states": lambda inputs, close, prices: states.estimate(prices, close)}
TREES = {"regime": sim_world.tree, "regime mean path": sim_world.mean_path,
         **{f"states {v}": partial(states.tree, variant=v) for v in "abcd"}}
TIME_LIMIT = float(os.environ.get("SEARCH_TIME_LIMIT", 600))
THREADS = int(os.environ.get("SEARCH_THREADS", 1))  # threads per solve


class SolveFailed(Exception):
    pass


def t1(config):
    """The same model at T = 1: one month on the tree's number of leaves (at least 200 scenarios), the same mean and lambda."""
    leaves = int(np.prod(config["branching"]))
    return {**config, "branching": (max(leaves, 200),), "stages": (1,)}


def spread(config):
    """T = 1 counting each trade's cost divided by the plan's months: the control for planning, with the budget paying
    the costs in full."""
    return {**t1(config), "cost_weight": 1 / sum(config["stages"])}


def inputs_at(pool, prices, close):
    """backtest.tree_inputs at an information cutoff, one file per pool and cutoff since the GARCH fits take seconds."""
    file = INPUTS / f"{pool}_{close:%Y-%m-%d}.pkl"
    if file.exists():
        try:
            return pickle.loads(file.read_bytes())
        except (PermissionError, FileNotFoundError):  # another worker is replacing it this moment (Windows, BeeGFS)
            pass  # the fit gives the same content
    result = backtest.tree_inputs(prices, close)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(result))
    try:
        tmp.replace(file)
    except PermissionError:  # Windows: another worker is writing the same file, with the same content
        tmp.unlink()
    return result


def with_mean(inputs, prices, close, mean):
    """inputs with the config's mean: "hist", mu of the estimation window (the T-bill keeps its yield)."""
    assert mean == "hist", f"unknown mean {mean}"
    return {**inputs, "m": backtest.estimates(prices, close)[0]}


def payout_shares(payout, decisions, start):
    """Per decision, the share paid out: in January and July, from six months after start."""
    return np.array([payout["share"] if d.month in (1, 7) and d >= start + pd.DateOffset(months=6) else 0.0 for d in decisions])


def payout_seen(payout, shares, k, tree):
    """The payout share at every decision node of a tree made at decision k, as the plan sees it: the payouts at its
    nodes' dates (view "plan") or only the one due now (view "now"). A payout between nodes is not seen."""
    elapsed = np.r_[0, tree["months"][:-1]]
    seen = np.array([shares[k + e] if k + e < len(shares) and (payout["view"] == "plan" or e == 0) else 0.0 for e in elapsed])
    return seen[tree["depth"][:len(tree["Sigma"])]]


def tree_factory(config, seed, pool, prices, decisions, stats, shares=None):
    """A strategy factory for backtest.run: at every decision a tree with the config's settings, seeded by (pool, cutoff,
    branching, stages, seed), and tree_model.solve. stats receives one (status, seconds, tree seconds, lambda) per solve; a
    solve that is not optimal stops the run and is reported. shares: payout_shares of a config with "payout"."""
    closes = backtest.cutoffs(prices, decisions)

    def make(Q, c, risky=None, impact=None):
        def trade(k, h, wealth):
            begin = time.perf_counter()
            base = with_mean(inputs_at(pool, prices, closes[k]), prices, closes[k], config["mean"])
            key = (pool, f"{closes[k]:%Y-%m-%d}", tuple(config["branching"]), tuple(config["stages"]), seed)
            forecast = {"forecast": FORECASTS[config["forecast"]](base, closes[k], prices)} if config.get("forecast") else {}
            build = TREES[config["tree"]] if config.get("tree") else fhs.tree
            tree = build(base, config["branching"], fhs.rng(*key), months=config["stages"], **forecast)
            kappa0 = impact[k] * backtest.fund_wealth(wealth)
            built = time.perf_counter() - begin
            payout = None if shares is None else payout_seen(config["payout"], shares, k, tree)
            r = tree_model.solve({**tree, "kappa": kappa0 * tree["factor"]}, h, c, config["lam"], base["risky"],
                                 config["cost_weight"], time_limit=TIME_LIMIT,
                                 params={"Threads": THREADS} if THREADS > 1 else None, payout=payout)
            stats.append((r["status"], r["seconds"], built, float(config["lam"])))
            if r["status"] != "optimal":
                raise SolveFailed(f"decision {k} ({decisions[k]:%Y-%m}): {r['status']} after {r['seconds']:.0f} s")
            return r["trade"]
        return backtest.normalised(trade)
    return make


def solve_again(config, seed, pool, prices, date, c, h, wealth=1.0):
    """One decision of a run, solved again from the holdings h (shares of wealth) to read its plan: tree_model.solve's
    result with the tree (and its impact coefficients), h and the assets. The run files keep only the trades made."""
    kept, solve = {"assets": list(prices.columns)}, tree_model.solve

    def keep(tree, h, *args, **kwargs):
        kept.update(solve(tree, h, *args, **kwargs), tree=tree, h=h)
        return kept

    tree_model.solve = keep
    try:
        tree_factory(config, seed, pool, prices, [date], [])(
            None, c, backtest.risky_assets(prices), backtest.impact_coefficients(prices, [date]))(0, h * wealth, wealth)
    finally:
        tree_model.solve = solve
    return kept


def key_of(config, pool, c, seed, start):
    named = config if isinstance(config, str) else sorted((a, repr(b)) for a, b in config.items())
    text = repr((named, pool, c, seed, str(start), PRICE_END))
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def run_one(config, pool, c, seed, start):
    """One run, or its file. config: a dict, or a benchmark's name (backtest.benchmarks). Returns {"config", "pool", "c",
    "seed", "start", "wealth", "log", "stats", "failed", "seconds"}, measured from start's trade close after the warm-up
    of WARMUP_QUARTERS quarters from cash."""
    start = pd.Timestamp(start)
    file = RUNS / f"{key_of(config, pool, c, seed, start)}.pkl"
    if file.exists():
        return pickle.loads(file.read_bytes())
    prices = backtest.pool_prices(pool)
    decisions = list(pd.date_range(start - pd.DateOffset(months=3 * WARMUP_QUARTERS), PRICE_END, freq="MS"))
    stats, failed, wealth, log = [], None, None, None
    begin = time.perf_counter()
    shares = None if isinstance(config, str) or not config.get("payout") else payout_shares(config["payout"], decisions, start)
    if isinstance(config, str):
        factory = backtest.benchmarks(prices, decisions)[config]
    else:
        factory = tree_factory(config, seed, pool, prices, decisions, stats, shares)
    try:
        w, lg = backtest.run(prices, {"run": factory}, decisions, c, payouts=shares)
        wealth, log = backtest.measured(w["run"], lg, prices.index[backtest.trade_days(prices, [start])[0]])
    except (SolveFailed, AssertionError) as e:
        failed = str(e)
    result = {"config": config, "pool": pool, "c": c, "seed": seed, "start": start, "wealth": wealth, "log": log,
              "stats": stats, "failed": failed, "seconds": time.perf_counter() - begin}
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(result))
    tmp.replace(file)
    print(f"{time.strftime('%H:%M:%S')} {pool} c={c} seed={seed} {time.perf_counter() - begin:.0f}s "
          f"{'FAILED ' + failed if failed else 'ok'} {config if isinstance(config, str) else key_of(config, pool, c, seed, start)}",
          flush=True)
    return result
