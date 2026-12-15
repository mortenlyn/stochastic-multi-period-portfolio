# Stochastic Multi-Period Portfolio Optimisation under Trading Costs and Changing Market Conditions

Code for our TIØ4550 project thesis at NTNU, *Stochastic Multi-Period Portfolio Optimisation under Trading Costs and Changing Market Conditions*, by Martin Sandaker Reve and Morten Madsen Lyngstad.

## Where the results of the thesis come from

Each notebook holds only tables and figures. They read the collected results and the cached prices in `data/` and solve no plans; `data.ipynb` fits the regime models again to shade the figures. Only `compute.ipynb` needs Gurobi, because it builds each problem to count its variables and constraints.

| Notebook | Content | In the thesis |
|---|---|---|
| `notebooks/data/data.ipynb` | Asset pools, the T-bill, the backtest periods and fitted market regimes | Chapter 6 and Appendix B: Tables 6 to 8, Figures 1 and 5 |
| `notebooks/compare/compare.ipynb` | Base comparison on 50 stocks, the spring of 2020 and the scenario tree of April 2020 | Section 7.1: Table 10, Figures 6 to 10 |
| `notebooks/costs/costs.ipynb` | Cost levels and cost weights | Section 7.2: Tables 11 and 12 |
| `notebooks/pools/pools.ipynb` | Sector and multi-asset ETF pools, runs measured from 2018 and 2020 | Section 7.3: Tables 13 to 15 |
| `notebooks/payouts/payouts.ipynb` | Known payouts | Section 7.4: Table 16 |
| `notebooks/states/states.ipynb` | Historical market states | Section 7.5: Tables 17 to 19 |
| `notebooks/regime_sim/regime_sim.ipynb` | Simulated market regimes on the three pools and the plans at entry into stress | Section 7.6 and Appendix D: Tables 20 and 23 to 25, Figures 11 and 12 |
| `notebooks/compute/compute.ipynb` | Problem sizes, solution times and run times | Appendix E: Tables 26 and 27 |

## The code

The pipeline goes from prices to estimates, scenario trees, models, the rolling backtest and the run scripts.

| File | Content |
|---|---|
| `build_data/prices.py` | Downloads daily closes and dollar volumes from Yahoo Finance and caches them in `data/` |
| `build_data/estimates.py` | Means and covariances of the estimation window, GARCH(1,1) fits and their stage variances |
| `scenario_generation/fhs.py` | The base model's scenario trees: filtered historical simulation with GARCH variances, moment-matched per node |
| `scenario_generation/states.py` | Scenario trees from historical market states, in four variants |
| `regime/sim_world.py` | The three-regime world (a hidden Markov model fitted to pre-2016 returns), its simulated paths, its trees and their mean path |
| `models/tree_model.py` | The multi-period model on a scenario tree (gurobipy). With one stage it is the cost-aware single-period model |
| `models/plainMarkovitz.py` | Classic Markowitz (Pyomo) |
| `models/benchmarks.py` | The trades of classic Markowitz and equal weight, net of costs |
| `evaluation/config.py` | Asset pools, position cap, impact-cost calibration and other constants |
| `evaluation/backtest.py` | The rolling monthly engine: estimates before each trade, costs, payouts, daily wealth and a trade log |
| `evaluation/search.py` | Runs one model on one pool, cost, seed and start, and stores the result in a file named by its settings |
| `evaluation/search_compare.py` | Runs and collects the historical backtests |
| `evaluation/search_regime_sim.py` | Runs and collects the simulated-regime study |
| `evaluation/april2020.py` | Solves the multi-period model's decisions of April 2020 again and stores their scenario trees and planned trades |
| `evaluation/stress_entry.py` | Solves decisions at entry into the simulated stress regime again, for the stochastic tree and the deterministic mean path |
| `evaluation/compare_tables.py` | The metrics, the Sharpe-ratio test and the tables and tree figures of the notebooks |

In the code, the run files and the collected results, "one-period" is the single-period model of the thesis. The tables and figures use the thesis's name.

## Setup

You need Python 3.12 and a full Gurobi license (an academic license works). The size-limited license that comes with the
`gurobipy` package is too small for the trees. From the repository root (Windows paths; use `.venv/bin` on Linux and macOS):

```sh
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python -m ipykernel install --sys-prefix --name markowitz-venv
```

## Data

`data/` is not part of the repository and is available from the authors. Unpack it into the repository root:

| File | Content |
|---|---|
| `data/prices.parquet`, `data/dollar_volume.parquet` | Daily closes and dollar volumes of every asset |
| `data/compare_grow_nodom*/collected.pkl` | The collected historical backtests, one folder per set of runs |
| `data/regime_sim/collected.pkl`, `data/regime_sim_stocks_50/collected.pkl` | The collected simulated-regime study |
| `data/april2020.pkl`, `data/stress_entry.pkl` | The plans solved again by `evaluation/april2020.py` and `evaluation/stress_entry.py` |

Without the collected files, the tables can only be made again by the full runs below. Missing prices are downloaded on first use, but Yahoo Finance re-adjusts past prices after every dividend, so newly downloaded prices can move the results slightly. All results in the thesis use the cached copy.
