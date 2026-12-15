import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ENVIRONMENT = dict(os.environ)  # as started, for the processes `queue` starts

# per set: its pools, costs, the start (its first trade from cash is nine months earlier) and the first day measured
MAIN = dict(pools=("stocks_50",), start="2015-01-01", first="2016-01-01")
SETS = {"compare": dict(MAIN, costs=(0, 0.005)),
        "cost2": dict(MAIN, costs=(0.02,)),
        "sectors10": dict(MAIN, pools=("sectors_10",), costs=(0.005, 0.02)),
        "multi10": dict(MAIN, pools=("multi_asset_10",), costs=(0.005, 0.02), start="2017-01-01",
                        first="2018-01-01"),  # DBC's prices begin 2006-02-06
        **{f"start{first[:4]}": dict(MAIN, costs=(0.005, 0.02), start=start, first=first)
           for start, first in (("2017-01-01", "2018-01-01"), ("2019-01-01", "2020-01-01"))},
        "cost1": dict(MAIN, costs=(0.01,)),
        "weights": dict(MAIN, costs=(0, 0.005, 0.01, 0.02)),
        **{name: dict(MAIN, costs=(0.005,)) for name in ("payout5", "payout20")},
        # one run per cell: the state tree has no seed
        "states": dict(MAIN, pools=("stocks_50", "sectors_10"), costs=(0, 0.005), seeds=(0,), tree="states"),
        "statesmulti10": dict(MAIN, pools=("multi_asset_10",), costs=(0, 0.005), seeds=(0,), tree="states",
                              start="2017-01-01", first="2018-01-01")}
TREE = (100, 10, 5)  # more root children than the 50 assets, 5,000 scenarios
SET = os.environ.get("COMPARE_SET", "compare")
assert SET in SETS, f"COMPARE_SET is one of {sorted(SETS)}"


def folder(name):
    """The set's folder under data/, as the finished runs are stored (grow: the fund grows with its wealth; nodom: the
    trees are used as drawn)."""
    return "compare_grow_nodom" + ("" if name == "compare" else f"_{name}")


# set before evaluation.search is imported, since config reads FUND_CONSTANT at import
os.environ.update(PRICE_END="2025-12-31", FUND_CONSTANT="0", SEARCH_ROOT=folder(SET))
os.environ.setdefault("SEARCH_TIME_LIMIT", "86400")  # 24 h per solve attempt: no real limit, but a hung solve is reported

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# evaluation.search first: it sets the environment's defaults before evaluation.config is read
from evaluation.search import ROOT, RUNS, key_of, payout_shares, run_one, spread, t1, tree_factory
from evaluation import backtest, config
from evaluation.config import ESTIMATION_MONTHS, PRICE_END, RF_TICKER, RISK_FREE, WARMUP_QUARTERS

# the settings every run must have; evaluation.config reads them once, at its first import
SETTINGS = dict(MONTHS_PER_STAGE=1, FUND_SIZE=1e10, FUND_CONSTANT=False, WARMUP_QUARTERS=3, MAX_SHARE=0.2,
                PRICE_END="2025-12-31")
wrong = {k: getattr(config, k) for k, v in SETTINGS.items() if getattr(config, k) != v}
assert not wrong, f"settings differ from the comparison's: {wrong}"

# cvar and dominance are unused but part of every run file's key, so they stay in the dict
CONFIG = {"mean": "hist", "lam": 2.0, "branching": TREE, "stages": (1, 2, 3), "cvar": None, "cost_weight": 1,
          "dominance": False}
BENCHMARK_MODELS = {"Classic Markowitz": "Deterministic classic", "Equal weight": "Equal weight"}


def compare_models():
    """The comparison's five models; the first, the multi-period model, is what timing() solves."""
    return {"Multi-period": CONFIG, "Cost-aware one-period": t1(CONFIG), "One-period, cost weight 1/6": spread(CONFIG),
            **BENCHMARK_MODELS}


def weight_models():
    """The cost-aware one-period model at cost weights 1/3 and 1/12; 1 and 1/6 are compare_models' own runs."""
    return {f"One-period, cost weight 1/{d}": {**t1(CONFIG), "cost_weight": 1 / d} for d in (3, 12)}


def payout_models(share):
    """The payout runs' four models for a share paid every January and July: the plan seeing its
    payouts at its decision nodes, the same seeing only the one due, its T = 1 and T = 1 with cost weight 1/6."""
    blind = {**CONFIG, "payout": {"share": share, "view": "now"}}
    return {"Plan, sees payouts": {**blind, "payout": {"share": share, "view": "plan"}}, "Plan, blind to payouts": blind,
            "One-period": t1(blind), "One-period, cost weight 1/6": spread(blind)}


# three monthly stages of three children, the forecast estimated at each cutoff
STATES = {"mean": "hist", "lam": 2.0, "branching": (3,) * 3, "stages": (1,) * 3, "cost_weight": 1, "forecast": "states"}


def states_models():
    """Per variant a-d the plan and its one-period model (the first stage alone), d's one-period with cost weights 1/6
    and 1/3 (the six months of the base plan and the three of this one), classic Markowitz and equal weight."""
    plans = {v: {**STATES, "tree": f"states {v}"} for v in "abcd"}
    one = {v: {**plan, "branching": (3,), "stages": (1,)} for v, plan in plans.items()}
    return {**{f"Plan {v}": plan for v, plan in plans.items()}, **{f"One-period {v}": o for v, o in one.items()},
            "One-period d, cost weight 1/6": {**one["d"], "cost_weight": 1 / 6}, **BENCHMARK_MODELS,
            "One-period d, cost weight 1/3": {**one["d"], "cost_weight": 1 / 3}}


MODEL_SETS = {"compare": compare_models, "states": states_models, "statesmulti10": states_models,
              **{name: compare_models for name in ("cost2", "sectors10", "multi10", "start2018", "start2020", "cost1")},
              "weights": weight_models, "payout5": lambda: payout_models(0.025), "payout20": lambda: payout_models(0.10)}
MODELS = MODEL_SETS[SET]()
POOLS, COSTS, SEEDS, FIRST = SETS[SET]["pools"], SETS[SET]["costs"], (0, 1, 2), SETS[SET]["first"]
START = pd.Timestamp(SETS[SET]["start"])


def tasks(name=SET):
    """(model, config, pool, c, seed) of a set, multi-period runs first. Benchmarks run once (seed 0)."""
    out = []
    for model, cfg in (MODELS if name == SET else MODEL_SETS[name]()).items():
        for pool in SETS[name]["pools"]:
            for c in SETS[name]["costs"]:
                for seed in (SETS[name].get("seeds", SEEDS) if isinstance(cfg, dict) else (0,)):
                    out.append((model, cfg, pool, c, seed))
    return out


def file_of(config, pool, c, seed):
    return RUNS / f"{key_of(config, pool, c, seed, START)}.pkl"


def claim(i):
    """Take run i of tasks(): creating its folder is atomic on shared storage, so two nodes never take one run."""
    try:
        (ROOT / "claims").mkdir(parents=True, exist_ok=True)
        os.mkdir(ROOT / "claims" / str(i))
    except FileExistsError:
        return False
    info = {"host": socket.gethostname(), "pid": os.getpid(), "time": time.time()}
    (ROOT / "claims" / str(i) / "info").write_text(json.dumps(info))
    return True


def unclaim(i):
    folder_ = ROOT / "claims" / str(i)
    for f in folder_.glob("*"):
        f.unlink()
    folder_.rmdir()


def claimed_run(i):
    """Run i of tasks() unless its file exists or it is claimed; writes "ok" or "FAILED <reason>" to claims/<i>/result."""
    model, cfg, pool, c, seed = tasks()[i]
    if file_of(cfg, pool, c, seed).exists() or not claim(i):
        return
    try:
        run = run_one(cfg, pool, c, seed, START)
    except BaseException:
        unclaim(i)
        raise
    (ROOT / "claims" / str(i) / "result").write_text("FAILED " + run["failed"] if run["failed"] else "ok")


def hours(name, cfg, pool):
    """A run's estimated hours on one thread, only to order the queue."""
    if not isinstance(cfg, dict):
        return 0.01
    if len(cfg["stages"]) == 1:
        return 0.1
    decisions = len(pd.date_range(pd.Timestamp(SETS[name]["start"]) - pd.DateOffset(months=3 * WARMUP_QUARTERS), PRICE_END,
                                  freq="MS"))
    return decisions * (0.1 if len(config.POOLS[pool]) > 20 else 0.01)


def queue(workers, names):
    """Every run of the named sets, `workers` at a time, each in its own process (COMPARE_SET is read at import),
    shortest first. "regimesim" adds the simulated-regime runs (needs their prep). Claimed runs are skipped, so several
    nodes can run the same command."""
    env = {k: v for k, v in ENVIRONMENT.items() if k != "COMPARE_SET"}
    jobs = []  # (hours, claim folder, command, environment)
    for name in names:
        if name == "regimesim":
            listed = subprocess.run([sys.executable, "-m", "evaluation.search_regime_sim", "list"], env=env,
                                    capture_output=True, text=True)
            assert listed.returncode == 0, f"search_regime_sim list failed (run its prep first): {listed.stderr}"
            for line in listed.stdout.splitlines():
                j = json.loads(line)
                jobs.append((j["hours"], Path(j["claim"]), ["evaluation.search_regime_sim", "one", str(j["index"])], env))
            continue
        claims = ROOT.parent / folder(name) / "claims"
        for i, (model, cfg, pool, c, seed) in enumerate(tasks(name)):
            jobs.append((hours(name, cfg, pool), claims / str(i), ["evaluation.search_compare", "one", str(i)],
                         {**env, "COMPARE_SET": name}))
    jobs.sort(key=lambda j: j[0])
    print(f"{time.strftime('%H:%M:%S')} {socket.gethostname()}: {len(jobs)} runs in the queue, {workers} workers", flush=True)

    def start(job):
        _, claim_folder, command, job_env = job
        if claim_folder.exists():
            return
        subprocess.run([sys.executable, "-m", *command], env=job_env)

    with ThreadPoolExecutor(workers) as threads:  # each thread waits for its process, which solves on one thread
        list(threads.map(start, jobs))


def timing(picks=(0, 70, -1)):
    """Solve the set's first model from cash at a few decisions of its first pool and last cost; prints tree and solve
    seconds, status and peak memory. Writes no run file."""
    try:
        import resource  # Linux only; on Windows the memory is reported as nan
    except ImportError:
        resource = None

    pool, c, (name, cfg) = POOLS[0], COSTS[-1], next(iter(MODELS.items()))
    prices = backtest.pool_prices(pool)
    start = START
    decisions = list(pd.date_range(start - pd.DateOffset(months=3 * WARMUP_QUARTERS), PRICE_END, freq="MS"))
    risky, stats = backtest.risky_assets(prices), []
    shares = payout_shares(cfg["payout"], decisions, start) if cfg.get("payout") else None
    strategy = tree_factory(cfg, 0, pool, prices, decisions, stats, shares)(None, c, risky,
                                                                              backtest.impact_coefficients(prices, decisions))
    for k in picks:
        k = k % len(decisions)
        strategy(k, np.zeros(prices.shape[1]), 1.0)
        status, solve, built = stats[-1][:3]
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2 if resource else float("nan")  # kB -> GB
        print(f"{SET}: {name}, {pool} {decisions[k]:%Y-%m}, tree {cfg['branching']}: tree {built:.0f} s, "
              f"solve {solve:.0f} s, {status}, peak memory {peak:.1f} GB", flush=True)


def check():
    """Check what a run needs on this machine (packages, full Gurobi licence, complete caches, write access, estimates,
    cores and memory), printing PASS or FAIL per item. A missing ticker would be downloaded, so caches are checked first."""
    import gurobipy as gp
    import importlib.metadata as meta
    from build_data import prices as price_cache
    from build_data.estimates import monthly_returns
    from models import tree_model

    results = []

    def item(name, test):
        try:
            detail = test()
            results.append(True)
            print(f"PASS  {name}{': ' + detail if detail else ''}", flush=True)
        except Exception as e:  # report every check, not only the first that fails
            results.append(False)
            print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)

    def packages():
        return ", ".join(f"{p} {meta.version(p)}" for p in ("numpy", "pandas", "scipy", "gurobipy", "pyomo", "joblib", "pyarrow"))

    def licence():
        m = gp.Model(env=tree_model.env())
        x = m.addMVar(3000)  # above the 2,000 variables of the size-limited licence that comes with pip's gurobipy
        m.setObjective(x.sum())
        m.addConstr(x.sum() >= 1)
        m.optimize()
        assert m.Status == gp.GRB.OPTIMAL, f"status {m.Status}"
        return f"Gurobi {'.'.join(map(str, gp.gurobi.version()))}, a 3,000-variable model solves"

    first_needed = pd.Timestamp(price_cache.START) + pd.Timedelta(days=7)  # load_prices' own test for extending back
    tickers = sorted({t for p in POOLS for t in backtest.POOLS[p]})

    def cache(path, extra=()):
        def test():
            assert path.exists(), f"{path} is missing"
            frame = pd.read_parquet(path)
            missing = sorted((set(tickers) | set(extra)) - set(frame.columns))
            assert not missing, f"tickers not in the cache: {missing}"
            assert frame.index[0] <= first_needed, f"starts {frame.index[0]:%Y-%m-%d}, after {price_cache.START}"
            assert frame.index[-1] >= pd.Timestamp(PRICE_END), f"ends {frame.index[-1]:%Y-%m-%d}, before {PRICE_END}"
            return f"{frame.shape[1]} tickers, {frame.index[0]:%Y-%m-%d} to {frame.index[-1]:%Y-%m-%d}"
        return test

    def writable():
        ROOT.mkdir(parents=True, exist_ok=True)
        probe = ROOT / f"probe.{os.getpid()}"
        probe.write_text("ok")
        probe.unlink()
        return str(ROOT)

    def estimates(pool):
        def test():
            prices = backtest.pool_prices(pool)
            decisions = list(pd.date_range(START - pd.DateOffset(months=3 * WARMUP_QUARTERS), PRICE_END, freq="MS"))
            closes = backtest.cutoffs(prices, decisions)
            for close in (closes[0], closes[-1]):
                inputs = backtest.tree_inputs(prices, close)
                assert np.isfinite(inputs["m"]).all() and np.isfinite(inputs["Sigma"]).all(), f"non-finite estimates at {close}"
                assert np.isfinite(backtest.impact_rates(prices, close)).all(), f"non-finite impact rates at {close}"
            months = len(monthly_returns(prices, prices.columns[backtest.risky_assets(prices)], closes[0], ESTIMATION_MONTHS))
            return (f"{len(decisions)} decisions, {closes[0]:%Y-%m-%d} and {closes[-1]:%Y-%m-%d} estimate, "
                    f"{months} estimation months at the first")
        return test

    def machine():
        info = "/proc/meminfo"  # Linux only; elsewhere the memory is reported as nan
        memory = [line for line in open(info) if line.startswith("MemAvailable")] if os.path.exists(info) else []
        gb = int(memory[0].split()[1]) / 1024 ** 2 if memory else float("nan")
        return f"{os.cpu_count()} logical cores, {gb:.0f} GB memory available"

    item("settings", lambda: ", ".join(f"{k} = {getattr(config, k)}" for k in SETTINGS))
    item("packages", packages)
    item("Gurobi licence", licence)
    item("price cache", cache(price_cache.CACHE, (RF_TICKER,)))
    item("dollar-volume cache", cache(price_cache.VOLUME_CACHE))
    item("write access", writable)
    if all(results[3:5]):  # with a ticker missing, load_prices would download it and rewrite the cache
        for pool in POOLS:
            item(f"estimates, {pool}", estimates(pool))
    else:
        print("SKIP  estimates: the caches must pass first, or loading the pools would download into them")
    item("machine", machine)
    print(f"\n{sum(results)} of {len(results)} checks pass" + ("" if all(results) else ": fix the FAIL lines before `run`"))


def status():
    done = failed = 0
    for model, cfg, pool, c, seed in tasks():
        f = file_of(cfg, pool, c, seed)
        if f.exists():
            run = pickle.loads(f.read_bytes())
            done += 1
            if run["failed"]:
                failed += 1
                print(f"FAILED {model} {pool} c={c} seed={seed}: {run['failed']}")
    print(f"{SET}: {done} of {len(tasks())} runs finished, {failed} failed, {len(tasks()) - done} missing")


def state_laws(pool):
    """Per measured decision the state law (states.estimate) without covariances, plus per state each asset's
    volatility and the mean pairwise correlation."""
    from scenario_generation import states
    prices = backtest.pool_prices(pool)
    decisions = pd.date_range(FIRST, PRICE_END, freq="MS")
    out = {}
    for d, close in zip(decisions, backtest.cutoffs(prices, decisions)):
        law = states.estimate(prices, close)
        vol = np.sqrt(np.diagonal(law["Sigma"], axis1=1, axis2=2))
        corr = law["Sigma"] / vol[:, :, None] / vol[:, None, :]
        n = vol.shape[1]
        out[d] = {**{k: law[k] for k in ("g", "P", "shares", "state")}, "vol": vol,
                  "corr": (corr.sum(axis=(1, 2)) - n) / (n * (n - 1))}
    return out


def collect():
    """Every finished run cut to FIRST and rebased to 1, with its log, solve statistics and the T-bill index, in one file."""
    runs = {}
    for model, cfg, pool, c, seed in tasks():
        f = file_of(cfg, pool, c, seed)
        if not f.exists():
            continue
        run = pickle.loads(f.read_bytes())
        entry = {"failed": run["failed"], "seconds": run["seconds"],
                 "solve_seconds": [x[1] for x in run["stats"]], "statuses": sorted({str(x[0]) for x in run["stats"]})}
        if not run["failed"]:
            entry["wealth"], entry["log"] = backtest.part(run["wealth"], run["log"], FIRST)
        runs[(pool, c, model, seed)] = entry
    tbill = {p: backtest.pool_prices(p)[RISK_FREE] for p in POOLS}
    laws = {p: state_laws(p) for p in POOLS} if SETS[SET].get("tree") == "states" else None
    out = ROOT / "collected.pkl"
    out.write_bytes(pickle.dumps({"set": SET, "pools": POOLS, "costs": COSTS, "tree": SETS[SET].get("tree", "R3"),
                                  "config": CONFIG, "first": FIRST, "models": list(MODELS), "configs": MODELS,
                                  "runs": runs, "tbill": tbill, "laws": laws}))
    print(f"{len(runs)} of {len(tasks())} runs written to {out}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "check":
        check()
    elif what == "timing":
        timing()
    elif what == "run":
        Parallel(n_jobs=int(sys.argv[2]))(delayed(claimed_run)(i) for i in range(len(tasks())))
    elif what == "one":
        claimed_run(int(sys.argv[2]))
    elif what == "queue":
        queue(int(sys.argv[2]), sys.argv[3:])
    elif what == "status":
        status()
    elif what == "collect":
        collect()
    else:
        raise SystemExit("check, timing, run <workers>, one <index>, queue <workers> <set> ..., status or collect")
