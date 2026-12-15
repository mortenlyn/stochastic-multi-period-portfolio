import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import BoxStyle
from scipy.stats import norm

from evaluation.config import RISK_FREE


def shown(name):
    """A model's name in the thesis: "single-period" for "one-period", the name the stored runs are keyed by."""
    return name.replace("one-period", "single-period").replace("One-period", "Single-period")


def rename_models(d):
    """A collected dict with its models under their thesis names (runs keyed (pool, cost, model, seed or path))."""
    d["runs"] = {(*k[:2], shown(k[2]), *k[3:]): r for k, r in d["runs"].items()}
    d["models"] = [shown(m) for m in d.get("models", [])]
    if isinstance(d.get("configs"), dict):
        d["configs"] = {shown(m): c for m, c in d["configs"].items()}
    return d


def load(data, folders):
    """{label: collected dict} for {label: folder} under data; a folder without collected.pkl is printed and left out."""
    out = {}
    for label, folder in folders.items():
        f = Path(data) / folder / "collected.pkl"
        if f.exists():
            out[label] = rename_models(pickle.loads(f.read_bytes()))
            # some stored files have no "costs": the costs of their runs
            out[label].setdefault("costs", tuple(sorted({c for _, c, _, _ in out[label]["runs"]})))
            failed = [k for k, r in out[label]["runs"].items() if r["failed"]]
            print(f"{label}: {len(out[label]['runs'])} runs collected, {len(failed)} failed", *failed, sep="\n  ")
        else:
            print(f"{label}: {f} not found, left out")
    return out


def col(log, name):
    return log[(name, "")] if (name, "") in log.columns else log[name]


def run_metrics(d, pool, run):
    """CAGR, volatility, Sharpe, turnover and costs a year of one run."""
    w, lg = run["wealth"], run["log"]
    r = w.pct_change().dropna()
    excess = r - d["tbill"][pool].reindex(w.index).pct_change().dropna()
    years = (w.index[-1] - w.index[0]).days / 365.25
    cagr = w.iloc[-1] ** (1 / years) - 1
    vol = r.std() * 252 ** 0.5
    cost = col(lg, "cost") / col(lg, "wealth before")
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": excess.mean() / r.std() * 252 ** 0.5,
            "Turnover a year": col(lg, "turnover").sum() / years, "Costs a year": cost.sum() / years}


def seeds(d, pool, c, model):
    """The finished runs of a model in a cell, by seed."""
    return [r for (p, cc, m, s), r in sorted(d["runs"].items(), key=lambda kv: kv[0][3])
            if p == pool and cc == c and m == model and not r["failed"]]


def summary(datasets, pool, models):
    """One row per (dataset, cost, model) present: the medians over seeds of run_metrics and the seed range of CAGR."""
    rows = []
    for label, d in datasets.items():
        for c in d["costs"]:
            for model in models:
                ms = [run_metrics(d, pool, r) for r in seeds(d, pool, c, model)]
                if ms:
                    rows.append({"set": label, "cost": c, "model": model,
                                 **pd.DataFrame(ms).median().to_dict(), "CAGR seed range": np.ptp([m["CAGR"] for m in ms])})
    return pd.DataFrame(rows).set_index(["set", "cost", "model"]) if rows else pd.DataFrame()


def daily_excess(d, pool, run):
    """The daily net returns minus the T-bill's over a run's measured days, the series of run_metrics' Sharpe ratio."""
    w = run["wealth"]
    return (w.pct_change() - d["tbill"][pool].reindex(w.index).pct_change()).dropna()


def sharpe_test(*series, per_year=252):
    """Test of equal Sharpe ratios for two return series on the same days (Ledoit & Wolf 2008, HAC delta method with a
    Newey-West covariance of the series' first two moments). Returns the Sharpe difference a - b annualised with
    per_year, its standard error and the one-sided p-value of a <= b. With four series the difference is that between two
    differences, (a - b) - (c - d)."""
    assert all(s.index.equals(series[0].index) for s in series), "the return series cover different days"
    sign = np.array([1, -1, -1, 1])[:len(series)]
    x = np.column_stack(series)
    n = len(x)
    mu, g = x.mean(axis=0), (x ** 2).mean(axis=0)
    y = np.column_stack([x - mu, x ** 2 - g])  # moment conditions of the mu and then the gamma of every series
    lags = int(4 * (n / 100) ** (2 / 9))
    psi = y.T @ y / n
    for j in range(1, lags + 1):
        gamma = y[j:].T @ y[:-j] / n
        psi += (1 - j / (lags + 1)) * (gamma + gamma.T)
    s = np.sqrt(g - mu ** 2)
    # a series held in the T-bill alone has excess returns of rounding noise: its Sharpe ratio is 0 and known
    flat = s < 1e-6
    assert not flat.all(), "every series is held in the T-bill alone"
    sr = np.where(flat, 0.0, mu / np.where(flat, 1.0, s))
    grad = np.r_[sign * g / s ** 3, -sign * mu / (2 * s ** 3)]
    grad[np.r_[flat, flat]] = 0
    se = np.sqrt(grad @ psi @ grad / n) * per_year ** 0.5
    diff = sign @ sr * per_year ** 0.5
    return diff, se, norm.sf(diff / se)


def paired(a_data, b_data, pool, c, model, against):
    """The daily excess returns of model and against on their common days, each the mean over its seeds (the one run of
    a benchmark); the two may come from different collected files of the same cell. None if either is missing."""
    a, b = seeds(a_data, pool, c, model), seeds(b_data, pool, c, against)
    if not a or not b:
        return None
    ea, eb = (pd.concat([daily_excess(d, pool, r) for r in rs], axis=1).mean(axis=1) for d, rs in ((a_data, a), (b_data, b)))
    return ea.align(eb, join="inner")


def tests(datasets, pool, model, against):
    """Per dataset and cost: the Sharpe ratio of model minus each of `against` with the p-values of sharpe_test. No
    multiple-testing correction: each p-value is for its cell alone."""
    rows = []
    for label, d in datasets.items():
        for c in d["costs"]:
            for other in against:
                pair = paired(d, d, pool, c, model, other)
                if pair is not None:
                    diff, se, p = sharpe_test(*pair)
                    rows.append({"set": label, "cost": c, "against": other, "Sharpe difference": diff,
                                 "p (two-sided)": 2 * np.minimum(p, 1 - p)})
    return pd.DataFrame(rows).set_index(["set", "cost", "against"]) if rows else pd.DataFrame()


THESIS_COLUMNS = ["CAGR", "Volatility", "Sharpe", "Sharpe difference", "p (two-sided)", "Turnover a year",
                  "Costs a year"]


def thesis_table(datasets, pool, ladder):
    """The thesis's table of one comparison: the models of `ladder` in its order, the plan last, with the plan's Sharpe
    ratio minus each row's and the two-sided p-value of the test."""
    plan, others = ladder[-1], ladder[:-1]
    table = summary(datasets, pool, ladder)
    if table.empty:
        return table
    gaps = tests(datasets, pool, plan, others)
    gaps.index = gaps.index.rename("model", level="against")
    table = table.join(gaps[["Sharpe difference", "p (two-sided)"]])
    cells = dict.fromkeys((s, c) for s, c, _ in table.index)
    return table.loc[[(s, c, m) for s, c in cells for m in ladder if (s, c, m) in table.index], THESIS_COLUMNS]


def risky_share(run):
    """The share of wealth in the risky assets after each month's trade, by the trade's date."""
    lg = run["log"]
    return pd.Series(1 - lg[("weights_after", RISK_FREE)].values, pd.DatetimeIndex(col(lg, "date")))


def net_trade(run):
    """The net purchases of risky assets in each month's trade as a share of the wealth before it, by the trade's date."""
    lg = run["log"]
    kept = (col(lg, "wealth after costs") / col(lg, "wealth before")).values
    return risky_share(run) * kept - (1 - lg[("weights_before", RISK_FREE)].values)


def mean_of(runs, series_of):
    """The mean over seeds of a series of each run; the runs share their dates."""
    return pd.concat([series_of(r) for r in runs], axis=1).mean(axis=1)


def stress_entries(d, pool, before=3, after=6):
    """(path, month) of every entry into the stress regime in a collected regime study: a trade whose cutoff lies in the
    stress regime while the previous trade's did not, with `before` measured months before it and `after` after it. The
    true regimes only tell which months are entries; no model sees them."""
    out = []
    for path in range(d["paths"]):
        run = next(r for (p, _, _, i), r in d["runs"].items() if (p, i) == (pool, path))
        regime = d["regimes"][pool, path]
        stress = regime.values[regime.index.searchsorted(pd.DatetimeIndex(col(run["log"], "date"))) - 1] == 2
        out += [(path, k) for k in range(before, len(stress) - after) if stress[k] and not stress[k - 1]]
    return out


# one colour per kind of model in every figure (the colour-blind-safe Okabe-Ito set), the first key found in the name
COLORS = [("cost weight", "#56B4E9"), ("Equal weight", "#CC79A7"), ("Classic", "#E69F00"), ("mean path", "#999999"),
          ("single-period", "#D55E00"), ("Single-period", "#D55E00"), ("multi-period", "#0072B2"), ("Multi-period", "#0072B2")]
DASHES = [("Equal weight", ":"), ("cost weight", "-."), ("single-period", "--"), ("Single-period", "--")]


def color(model):
    return next(c for key, c in COLORS if key in model)


def dash(model):
    return next((d for key, d in DASHES if key in model), "-")


def label(value, level):
    """A panel or group label: c = 0.5 % for a cost, Multi Asset 10 for a pool name."""
    return f"c = {100 * value:g} %" if level == "cost" else value.replace("_", " ").title()


def signed(v):
    return "0.0%" if abs(v) < 5e-4 else f"{v:+.1%}".replace("-", "−")


SOLD_BOUGHT = LinearSegmentedColormap.from_list("", ["#5e2a7e", "#a97fc0", "#f4f4f4", "#5fb79a", "#006b4d"])


def draw_tree(ax, table, height, column, fmt, cmap, norm, heads):
    """The decision nodes of a plan that `height` gives a place, from left to right by stage, coloured and labelled by a
    column of table (every decision node, with its parent and stage); the thin lines are the branches left out. heads:
    a (name, note) over each stage."""
    top, box = max(height.values()), BoxStyle("Round", pad=0, rounding_size=0.35)(-1.68, -0.62, 3.36, 1.24, 1)
    for n, y in height.items():
        x, v = table.stage[n], table[column][n]
        shown = [height[m] for m in height if table.parent[m] == n]
        if shown:
            left_out = np.linspace(min(shown) - 0.45, max(shown) + 0.45, (table.parent == n).sum() - len(shown))
            ax.plot([x, x + 0.5], [np.full(len(left_out), y), (y + left_out) / 2], color="#bdbcb6", lw=0.3, zorder=0)
            ax.plot([x, x + 1], [np.full(len(shown), y), shown], color="#8c8c8c", lw=1, zorder=1)
        fill = cmap(norm(v))
        dark = np.dot(np.power(fill[:3], 2.2), (0.2126, 0.7152, 0.0722)) < 0.18  # luminance: below it white text is easier
        ax.scatter(x, y, s=33 ** 2, marker=box, color=[fill], ec="#52514e" if x else "#0b0b0b", lw=0.5 if x else 1.6, zorder=2)
        ax.text(x, y, fmt(v), ha="center", va="center_baseline", fontsize=7.5, color="white" if dark else "#0b0b0b", zorder=3)
    for x, (name, note) in enumerate(heads):
        ax.text(x, top + 1.45, name, ha="center", fontsize=8.5)
        ax.text(x, top + 0.9, note, ha="center", fontsize=7, color="#52514e")
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(-0.95, top + 2.15)
    ax.axis("off")


pd.set_option("styler.format.precision", 3)  # the costs in a table's index
FORMATS = {"CAGR": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.3f}", "Turnover a year": "{:.2f}",
           "Costs a year": "{:.3%}", "Sharpe difference": "{:+.3f}", "p (two-sided)": "{:.3f}"}
