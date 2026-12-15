import os
import sys

SMOKE = os.environ.get("REGIME_SIM_SMOKE") == "1"
DEFAULT_POOLS = ("multi_asset_10", "sectors_10")
# REGIME_SIM_POOLS=stocks_50 runs the study on the 50 stocks, in data/regime_sim_stocks_50
POOLS = tuple(os.environ.get("REGIME_SIM_POOLS", ",".join(DEFAULT_POOLS)).split(","))
FOLDER = "regime_sim" + ("" if POOLS == DEFAULT_POOLS else "_" + "_".join(POOLS))
# set before evaluation.search is imported: it only sets defaults, and evaluation.config reads these once, at import
os.environ.update(PRICE_END="2025-12-31", FUND_SIZE="1e10", FUND_CONSTANT="1",
                  WARMUP_QUARTERS="3", MAX_SHARE="0.2", SEARCH_ROOT=FOLDER + ("_smoke" if SMOKE else ""))
os.environ.setdefault("SEARCH_TIME_LIMIT", "86400")  # 24 h per solve attempt: no real limit, but a hung solve is reported

import json
import pickle
import socket
import subprocess
import time

import numpy as np
import pandas as pd

from evaluation import search  # first: it sets environment defaults before evaluation.config is read
from evaluation import backtest, config
from evaluation.config import RISK_FREE
from regime import sim_world
from scenario_generation import fhs

SETTINGS = dict(FUND_SIZE=1e10, FUND_CONSTANT=True, MAX_SHARE=0.2)
wrong = {k: getattr(config, k) for k, v in SETTINGS.items() if getattr(config, k) != v}
assert not wrong, f"settings differ from the simulation's: {wrong}"

ROOT = search.ROOT
RUNS, WORLDS, PATHS = ROOT / "runs", ROOT / "worlds", ROOT / "paths"

# DBC, IYR and GOOGL (the last of the 50 stocks) listed; every pool's fit ends before 2016
FIT = {"multi_asset_10": ("2006-03-01", "2015-12-31"), "sectors_10": ("2000-07-03", "2015-12-31"),
       "stocks_50": ("2004-08-19", "2015-12-31")}
assert set(POOLS) <= set(FIT), f"no fit window for {set(POOLS) - set(FIT)}: add one to FIT"
MARKET_REGIMES = ("stocks_50",)  # pools whose regimes are the equal-weight market's (sim_world.fit_on_market)
VOLUME_DAYS = ("2013-01-01", "2015-12-31")  # each asset's constant dollar volume: its median over these days
DATES = pd.bdate_range("2000-01-03", "2016-06-30")  # a path's days: ten years of estimation window, then the decisions
DECISIONS = list(pd.date_range("2010-01-01", periods=14 if SMOKE else 69, freq="MS"))
FIRST = DECISIONS[3 if SMOKE else 9]  # measured from this decision's trade close: the nine before are the warm-up
N_PATHS = 2 if SMOKE else 100
COSTS = (0.005, 0.02)
TREE = (12, 4, 3) if SMOKE else (100, 10, 5)  # the base model's tree

REGIME = {"mean": "hist", "lam": 2.0, "branching": TREE, "stages": (1, 2, 3), "cvar": None, "cost_weight": 1,
          "dominance": False, "tree": "regime", "forecast": "regime world"}  # search_compare's keys, and the regime tree
MEAN_PATH = "Regime mean path"  # the multi-period model on the tree's expected path
MODELS = {"Regime multi-period": REGIME, MEAN_PATH: {**REGIME, "tree": "regime mean path"},
          "Regime one-period": search.t1(REGIME), "Regime one-period, cost weight 1/6": search.spread(REGIME),
          "Classic Markowitz": "Deterministic classic", "Equal weight": "Equal weight"}
TASKS = [(pool, c, path, model) for path in range(N_PATHS) for pool in POOLS for c in COSTS for model in MODELS]


def write(file, data):
    """Write bytes atomically, so a reader on another node never sees half a file."""
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_name(f"{file.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(file)


def run_file(pool, c, path, model):
    return RUNS / f"{pool}_p{path}_c{c:g}_{model.replace(' ', '_').replace(',', '').replace('/', '-')}.pkl"


def hours(pool, c, path, model):
    """A run's estimated hours on one thread, only to order the queue. One-period and mean-path runs are ordered model
    by model over the paths, so runs on the same path do not fit the same cached GARCH inputs at once."""
    cfg = MODELS[model]
    if not isinstance(cfg, dict):
        return 0.01 + 1e-5 * path
    if len(cfg["stages"]) == 1 or model == MEAN_PATH:
        rank = ((list(MODELS).index(model) * len(COSTS) + COSTS.index(c)) * N_PATHS + path) * len(POOLS) + POOLS.index(pool)
        return 0.1 + 1e-7 * rank
    return (0.1 if len(config.POOLS[pool]) > 20 else 0.01) * len(DECISIONS) + 1e-5 * path


# --- the worlds and the paths ----------------------------------------------------------------------------------------

def fit_world(pool):
    """The pool's world from its real days in FIT (sim_world.fit, or fit_on_market for MARKET_REGIMES), the T-bill's
    mean daily rate over them and each asset's median dollar volume over VOLUME_DAYS."""
    prices = backtest.pool_prices(pool).loc[FIT[pool][0]:FIT[pool][1]]
    risky = backtest.risky_assets(prices)
    names = sorted(prices.columns[risky])
    logs = np.log(prices[names]).diff().iloc[1:]
    assert logs.notna().all().all(), f"{pool}: missing prices in {FIT[pool]}"
    world = (sim_world.fit_on_market if pool in MARKET_REGIMES else sim_world.fit)(logs)
    volume = backtest.dollar_volume(tuple(names)).loc[VOLUME_DAYS[0]:VOLUME_DAYS[1], names].median()
    assert volume.notna().all() and (volume > 0).all(), f"{pool}: no dollar volume in {VOLUME_DAYS}"
    return {**world, "rf": float(prices[RISK_FREE].pct_change().iloc[1:].mean()), "volume": volume.values}


def world_of(pool):
    return sim_world.prepared(pickle.loads((WORLDS / f"{pool}.pkl").read_bytes()))


def make_path(pool, path, world):
    """A path of the world on DATES: risky prices from 1.0, the T-bill's index at the world's rate, the filtered regime
    probabilities, the true regimes and the constant dollar volume."""
    x, s = sim_world.simulate(world, len(DATES), fhs.rng("regime sim path", pool, path))
    prices = pd.DataFrame(np.exp(np.cumsum(x, axis=0)), index=DATES, columns=world["names"])
    prices[RISK_FREE] = (1 + world["rf"]) ** np.arange(1, len(DATES) + 1)
    filtered = pd.DataFrame(sim_world.filtered(world, x), index=DATES)
    volume = pd.DataFrame(np.tile(world["volume"], (len(DATES), 1)), index=DATES, columns=world["names"])
    return {"prices": prices, "filtered": filtered, "regimes": s, "volume": volume}


def path_of(pool, path):
    return pickle.loads((PATHS / f"{pool}_{path}.pkl").read_bytes())


def prep():
    """The worlds (fitted, then checked against a direct simulation: sim_world.verify) and every path, each file
    written once; a second prep keeps what exists."""
    for pool in POOLS:
        file = WORLDS / f"{pool}.pkl"
        if not file.exists():
            begin = time.perf_counter()
            write(file, pickle.dumps(fit_world(pool)))
            print(f"{pool}: world fitted in {time.perf_counter() - begin:.0f} s", flush=True)
        world = world_of(pool)
        stay = np.diag(world["A"])
        print(f"{pool}: window {world['window']}, log likelihood {world['loglik']:.1f}, daily stay {np.round(stay, 4)} "
              f"(expected days {np.round(1 / (1 - stay), 1)}), stationary {np.round(world['start'], 3)}, annualised vol "
              f"{np.round(np.sqrt(252 * np.einsum('kii->ki', world['cov']).mean(axis=1)), 3)}, annualised mean "
              f"{np.round(252 * world['mu'].mean(axis=1), 3)}", flush=True)
        sim_world.verify(world, fhs.rng("regime sim verify", pool))
        for path in range(N_PATHS):
            f = PATHS / f"{pool}_{path}.pkl"
            if not f.exists():
                write(f, pickle.dumps(make_path(pool, path, world)))
        print(f"{pool}: {N_PATHS} paths in {PATHS}", flush=True)


# --- the runs --------------------------------------------------------------------------------------------------------

def run_model(pool, c, path, model):
    """One run from cash over DECISIONS on a path, cut to FIRST's trade close; its file holds the daily wealth, the trade
    log, the monthly net returns over the T-bill and the solve statistics."""
    world, data = world_of(pool), path_of(pool, path)
    prices = data["prices"]
    backtest.VOLUME = data["volume"]
    sim_world.STATE.update(world=world, filtered=data["filtered"])
    assert list(prices.columns[backtest.risky_assets(prices)]) == world["names"], "the path's assets are not the world's"
    cfg, stats, failed, wealth, log, excess = MODELS[model], [], None, None, None, None
    if isinstance(cfg, str):
        factory = backtest.benchmarks(prices, DECISIONS)[cfg]
    else:
        factory = search.tree_factory(cfg, 0, f"{pool}_p{path}", prices, DECISIONS, stats)
    begin = time.perf_counter()
    try:
        w, lg = backtest.run(prices, {"run": factory}, DECISIONS, c)
        wealth, log = backtest.measured(w["run"], lg, prices.index[backtest.trade_days(prices, [FIRST])[0]])
        days = pd.DatetimeIndex(log[("date", "")]).append(pd.DatetimeIndex([wealth.index[-1]]))
        tbill = prices[RISK_FREE].reindex(days).values
        excess = pd.Series(wealth.reindex(days).values[1:] / wealth.reindex(days).values[:-1] - tbill[1:] / tbill[:-1],
                           index=days[:-1].to_period("M"))
    except (search.SolveFailed, AssertionError) as e:
        failed = str(e)
    result = {"pool": pool, "c": c, "path": path, "model": model, "config": cfg, "wealth": wealth, "log": log,
              "excess": excess, "stats": stats, "failed": failed, "seconds": time.perf_counter() - begin}
    write(run_file(pool, c, path, model), pickle.dumps(result))
    return result


def claim(i):
    """Take run i for this process: creating its folder is atomic on shared storage (search_compare.claim)."""
    try:
        (ROOT / "claims").mkdir(parents=True, exist_ok=True)
        os.mkdir(ROOT / "claims" / str(i))
    except FileExistsError:
        return False
    (ROOT / "claims" / str(i) / "info").write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                                                "time": time.time()}))
    return True


def unclaim(i):
    folder = ROOT / "claims" / str(i)
    for f in folder.glob("*"):
        f.unlink()
    folder.rmdir()


def claimed_run(i):
    """Run i unless its file exists or it is claimed; a run that raises frees its claim, one that ends writes "ok" or
    "FAILED <reason>" to claims/<i>/result."""
    pool, c, path, model = TASKS[i]
    if run_file(pool, c, path, model).exists() or not claim(i):
        return
    try:
        run = run_model(pool, c, path, model)
    except BaseException:
        unclaim(i)
        raise
    (ROOT / "claims" / str(i) / "result").write_text("FAILED " + run["failed"] if run["failed"] else "ok")
    print(f"{time.strftime('%H:%M:%S')} {pool} p{path} c={c} {model}: {run['seconds']:.0f} s "
          f"{'FAILED ' + run['failed'] if run['failed'] else 'ok'}", flush=True)


def listing():
    """Every run as a JSON line {index, hours, claim}, for search_compare's queue; exits with an error before prep."""
    missing = [p for p in POOLS if not (WORLDS / f"{p}.pkl").exists() or not (PATHS / f"{p}_{N_PATHS - 1}.pkl").exists()]
    if missing:
        raise SystemExit(f"no world or paths for {missing}: run `python -m evaluation.search_regime_sim prep` first")
    for i, t in enumerate(TASKS):
        print(json.dumps({"index": i, "hours": hours(*t), "claim": str(ROOT / "claims" / str(i))}))


def status():
    claims = ROOT / "claims"
    ok = failed = running = 0
    for i in range(len(TASKS)):
        folder = claims / str(i)
        if not folder.exists():
            continue
        result = folder / "result"
        if not result.exists():
            running += 1
        elif result.read_text().startswith("ok"):
            ok += 1
        else:
            failed += 1
            print(f"FAILED {TASKS[i]}: {result.read_text()[:300]}")
    print(f"regime simulation: {ok} ok, {failed} failed, {running} running, {len(TASKS) - ok - failed - running} not "
          f"started, of {len(TASKS)}")


def collect():
    """Every finished run's monthly net returns over the T-bill, wealth, log and solve record, the worlds and the true
    regime of every day of each path, in one file for the notebook."""
    runs = {}
    for pool, c, path, model in TASKS:
        f = run_file(pool, c, path, model)
        if f.exists():
            r = pickle.loads(f.read_bytes())
            runs[(pool, c, model, path)] = {k: r[k] for k in ("failed", "seconds", "excess", "wealth", "log")} | {
                "solve_seconds": [x[1] for x in r["stats"]], "statuses": sorted({str(x[0]) for x in r["stats"]})}
    worlds = {p: pickle.loads((WORLDS / f"{p}.pkl").read_bytes()) for p in POOLS if (WORLDS / f"{p}.pkl").exists()}
    regimes = {(p, i): pd.Series(path_of(p, i)["regimes"], DATES) for p in POOLS for i in range(N_PATHS)}
    write(ROOT / "collected.pkl", pickle.dumps({"pools": POOLS, "costs": COSTS, "paths": N_PATHS, "models": list(MODELS),
                                                "configs": MODELS, "worlds": worlds, "regimes": regimes, "runs": runs,
                                                "decisions": DECISIONS, "first": FIRST}))
    print(f"{len(runs)} of {len(TASKS)} runs written to {ROOT / 'collected.pkl'}")


def check():
    """What the runs need on this machine, each line PASS or FAIL: the packages (hmmlearn too), a Gurobi licence that is
    not the size-limited pip one, the caches with every ticker over the fit windows, and write access."""
    import gurobipy as gp
    import importlib.metadata as meta
    from build_data import prices as price_cache
    from models import tree_model

    results = []

    def item(name, test):
        try:
            detail = test()
            results.append(True)
            print(f"PASS  {name}{': ' + detail if detail else ''}", flush=True)
        except Exception as e:
            results.append(False)
            print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)

    def packages():
        return ", ".join(f"{p} {meta.version(p)}" for p in ("numpy", "pandas", "scipy", "gurobipy", "hmmlearn", "joblib"))

    def licence():
        m = gp.Model(env=tree_model.env())
        x = m.addMVar(3000)
        m.setObjective(x.sum())
        m.addConstr(x.sum() >= 1)
        m.optimize()
        assert m.Status == gp.GRB.OPTIMAL, f"status {m.Status}"
        return f"Gurobi {'.'.join(map(str, gp.gurobi.version()))}"

    def caches():
        tickers = sorted({t for p in POOLS for t in config.POOLS[p]})
        prices, volume = pd.read_parquet(price_cache.CACHE), pd.read_parquet(price_cache.VOLUME_CACHE)
        for frame, label in ((prices, "prices"), (volume, "dollar volume")):
            missing = sorted(set(tickers) - set(frame.columns))
            assert not missing, f"{label}: not in the cache: {missing}"
        for pool in POOLS:
            names = config.POOLS[pool]
            window = prices.loc[FIT[pool][0]:FIT[pool][1], names]
            assert window.notna().all().all(), f"{pool}: missing prices in {FIT[pool]}"
        return f"{len(tickers)} tickers over the fit windows"

    def writable():
        ROOT.mkdir(parents=True, exist_ok=True)
        probe = ROOT / f"probe.{os.getpid()}"
        probe.write_text("ok")
        probe.unlink()
        return str(ROOT)

    item("settings", lambda: ", ".join(f"{k} = {getattr(config, k)}" for k in SETTINGS))
    item("packages", packages)
    item("Gurobi licence", licence)
    item("price and volume caches", caches)
    item("write access", writable)
    print(f"\n{sum(results)} of {len(results)} checks pass" + ("" if all(results) else ": fix the FAIL lines first"))


def timing(picks=(0, 34, -1)):
    """Solve the multi-period model from cash at a few decisions of path 0 (first pool, higher cost); prints tree and
    solve seconds, status and peak memory. Needs prep; writes no run file."""
    try:
        import resource  # Linux only; on Windows the memory is reported as nan
    except ImportError:
        resource = None

    pool, c, path = POOLS[0], COSTS[-1], 0
    data = path_of(pool, path)
    prices = data["prices"]
    backtest.VOLUME = data["volume"]
    sim_world.STATE.update(world=world_of(pool), filtered=data["filtered"])
    impact = backtest.impact_coefficients(prices, DECISIONS)
    model, stats = "Regime multi-period", []
    strategy = search.tree_factory(MODELS[model], 0, f"{pool}_p{path}", prices, DECISIONS, stats)(
        None, c, backtest.risky_assets(prices), impact)
    for k in picks:
        k = k % len(DECISIONS)
        strategy(k, np.zeros(prices.shape[1]), 1.0)
        status, solve, built = stats[-1][:3]
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2 if resource else float("nan")  # GB
        print(f"{model}, {pool} p{path} {DECISIONS[k]:%Y-%m}, tree {TREE}: tree and inputs {built:.0f} s, solve "
              f"{solve:.0f} s, {status}, peak memory {peak:.1f} GB", flush=True)


def smoke(workers=4):
    """The study at SMOKE's size in its own folder: prep, every run, collect, and each run's mean excess return."""
    if not SMOKE:
        env = {**os.environ, "REGIME_SIM_SMOKE": "1"}
        raise SystemExit(subprocess.run([sys.executable, "-m", "evaluation.search_regime_sim", "smoke", str(workers)],
                                        env=env).returncode)
    from joblib import Parallel, delayed

    prep()
    begin = time.perf_counter()
    Parallel(n_jobs=workers)(delayed(claimed_run)(i) for i in range(len(TASKS)))
    status()
    collect()
    for (pool, c, model, path), r in sorted(pickle.loads((ROOT / "collected.pkl").read_bytes())["runs"].items()):
        detail = r["failed"] or f"mean excess {1200 * r['excess'].mean():+.2f} % a year over {len(r['excess'])} months"
        print(f"{pool} c={c:g} p{path} {model}: {detail}, {r['seconds']:.0f} s")
    print(f"smoke study: {time.perf_counter() - begin:.0f} s")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "check":
        check()
    elif what == "prep":
        prep()
    elif what == "smoke":
        smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif what == "list":
        listing()
    elif what == "one":
        claimed_run(int(sys.argv[2]))
    elif what == "status":
        status()
    elif what == "collect":
        collect()
    elif what == "timing":
        timing()
    else:
        raise SystemExit("check, prep, smoke [workers], list, one <index>, status, timing or collect")
