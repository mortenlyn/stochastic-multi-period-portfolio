from functools import cache

import numpy as np
import pandas as pd

from build_data.estimates import garch, garch_stage_variances, monthly_estimates
from build_data.prices import load_dollar_volume, load_prices
from evaluation.config import (C, DAYS_PER_MONTH, ESTIMATION_MONTHS, FUND_CONSTANT, FUND_SIZE, IMPACT_COST, IMPACT_DAYS,
                               IMPACT_SHARE, LAMBDA, LOOKAHEAD, MAX_SHARE, MONTHS_PER_STAGE, POOLS, PRICE_END, RF_TICKER,
                               RISK_FREE, STAGE_FREQ, T)
from models.benchmarks import markowitz_trade, rebalance_to_equal
from scenario_generation import fhs

# dollar volume on the dates of simulated price paths (set by evaluation.search_regime_sim); None: read from the cache
VOLUME = None


def pool_prices(pool):
    """Daily closes of a pool's assets. With RISK_FREE set, the last column is a T-bill index that grows each day by
    that day's ^IRX rate / 252."""
    prices = load_prices(POOLS[pool])
    if RISK_FREE:
        rate = load_prices([RF_TICKER])[RF_TICKER].reindex(prices.index, method="ffill") / 100 / 252
        prices[RISK_FREE] = (1 + rate).cumprod()
    return prices.loc[:PRICE_END] if PRICE_END else prices

def risky_assets(prices):
    """Per column, False for the risk-free asset. It trades without cost, is exempt from the position cap, is left out
    of 1/N, and its return is known instead of estimated."""
    return np.asarray(prices.columns != RISK_FREE)

def estimates(prices, close, months=MONTHS_PER_STAGE):
    """mu, Sigma per stage of `months` months at a close, in the column order of prices. The risk-free asset's return is
    its yield at the close (that day's accrual * 21 trading days), with zero variance and covariances."""
    risky = risky_assets(prices)
    mu, Sigma = np.zeros(len(risky)), np.zeros((len(risky),) * 2)
    mu[risky], Sigma[np.ix_(risky, risky)] = monthly_estimates(prices, prices.columns[risky], close, ESTIMATION_MONTHS,
                                                               months)
    if not risky.all():
        mu[~risky] = prices[RISK_FREE].pct_change()[close] * 21 * months
    return mu, Sigma

def trade_days(prices, dates):
    """Row of each date's trade close: the first trading day on or after the date. With PRICE_END, a date after it maps to
    the last close."""
    rows = prices.index.searchsorted(pd.DatetimeIndex(dates))
    return np.minimum(rows, len(prices) - 1) if PRICE_END else rows

def cutoffs(prices, dates):
    """Each date's information cutoff: the last close before it. Forecasts use prices up to it, one close before the
    trade, so no forecast sees the price it trades at."""
    return prices.index[trade_days(prices, dates) - 1]

def bounds(decisions):
    """Decision dates plus LOOKAHEAD more stage starts."""
    return pd.date_range(decisions[0], periods=len(decisions) + LOOKAHEAD, freq=STAGE_FREQ)

def quarterly_returns(prices, decisions):
    """Q[k, i]: realized return of asset i over stage k, from trade close k to trade close k + 1, for every date of
    bounds() but the last."""
    p = prices.values[trade_days(prices, bounds(decisions))]
    return p[1:] / p[:-1] - 1

@cache
def dollar_volume(tickers):
    return load_dollar_volume(list(tickers))

def months_before(close, index):
    """Per date of index, how many calendar months before the close's month it lies (0 in that month)."""
    return close.year * 12 + close.month - (index.year * 12 + index.month)

def impact_rates(prices, close):
    """Per asset at a cutoff, the impact rate k such that a trade of q dollars costs k * q^2 dollars:
    k = IMPACT_COST * (sigma / sigma_bar) / (IMPACT_SHARE * ADV), with ADV (mean daily dollar volume) and sigma (daily
    volatility) over the last IMPACT_DAYS trading days and sigma_bar over the estimation window. 0 for the risk-free
    asset."""
    risky = risky_assets(prices)
    names = prices.columns[risky]
    daily = prices.loc[:close, names].pct_change()
    recent = daily.iloc[-IMPACT_DAYS:].std()
    window = daily[months_before(close, daily.index) < ESTIMATION_MONTHS].std()
    volume = dollar_volume(tuple(names)) if VOLUME is None else VOLUME
    adv = volume.loc[:close].iloc[-IMPACT_DAYS:].mean()[names]
    assert adv.notna().all() and (adv > 0).all() and recent.notna().all(), "no volume or prices for the impact rates"
    k = np.zeros(len(risky))
    k[risky] = IMPACT_COST * (recent / window).values / (IMPACT_SHARE * adv.values)
    return k

def impact_coefficients(prices, decisions):
    """FUND_SIZE * impact_rates at the cutoff of each date of bounds(), one row per date: a trade dh in start-wealth
    units costs sum_i coef_i * dh_i^2 in those units. None without impact (FUND_SIZE = 0)."""
    if not FUND_SIZE:
        return None
    return FUND_SIZE * np.array([impact_rates(prices, close) for close in cutoffs(prices, bounds(decisions))])

def fund_wealth(wealth):
    """The fund's size relative to its start, which the impact costs scale with: its wealth, or 1 with FUND_CONSTANT."""
    return 1 if FUND_CONSTANT else wealth

def normalised(strategy):
    """Solve at wealth 1 and scale back, so the risk aversion does not drift with wealth (the risk term grows with
    wealth^2, the return with wealth). The actual wealth is passed on for the impact costs."""
    return lambda k, h, wealth: wealth * strategy(k, h / wealth, wealth)

def equal_weight(Q, c, risky=None, impact=None):
    """1/N over the risky assets, rebalanced at every decision, no forecast. The risk-free asset is never held."""
    risky = np.ones(Q.shape[1], bool) if risky is None else risky
    N = risky.sum()

    def trade(k, h, wealth):
        if impact is not None:  # W/N per asset such that the trade's proportional and impact costs use up the rest
            return rebalance_to_equal(h[risky], c, impact[k][risky] / (wealth / fund_wealth(wealth)), wealth) / N * risky
        return (wealth / (N * (1 + c)) if not h.any() else rebalance_to_equal(h[risky], c) / N) * risky
    return trade

def classic(prices, decisions):
    """Classic Markowitz: at every decision plainMarkovitz with mu, Sigma from estimates and lambda = LAMBDA; the engine
    charges the costs."""
    closes = cutoffs(prices, decisions)

    def make(Q, c, risky=None, impact=None):
        def trade(k, h, wealth):
            mu, Sigma = estimates(prices, closes[k])
            return markowitz_trade(h, mu, Sigma, LAMBDA, c, risky,
                                   None if impact is None else impact[k] * fund_wealth(wealth))
        return normalised(trade)
    return make


def benchmarks(prices, decisions):
    """The two benchmarks by the names their run files are keyed with: classic Markowitz and equal weight."""
    return {"Deterministic classic": classic(prices, decisions), "Equal weight": equal_weight}

def window_returns(prices, close):
    """Daily returns of the risky assets in the estimation window's months up to the close (missing before a listing)."""
    daily = prices.loc[:close, prices.columns[risky_assets(prices)]].pct_change()
    return daily[months_before(close, daily.index) < ESTIMATION_MONTHS]

def garch_covariances(prices, close, Sigma, stages):
    """Stage covariances (stages, N, N) at a cutoff from GARCH fits on the window's daily returns, and the fits. A fit
    that is not usable takes the median (alpha, beta) of the usable fits."""
    assert MONTHS_PER_STAGE == 1, "GARCH stage variances are per month"
    risky = risky_assets(prices)
    returns = [r.dropna().values for _, r in window_returns(prices, close).items()]
    fits = [garch(r) for r in returns]
    usable = [f for f in fits if f["ok"]]
    assert usable, "no usable GARCH fit"
    median = tuple(np.median([f[p] for f in usable]) for p in ("alpha", "beta"))
    fits = [f if f["ok"] else {**garch(r, median), "ok": False} for f, r in zip(fits, returns)]
    return garch_stage_covariances(Sigma, fits, stages, risky), fits

def garch_stage_covariances(Sigma, fits, stages, risky):
    """Sigma with each risky asset's standard deviation scaled per stage by sqrt(v_h / (21 * vbar)), v_h its GARCH stage
    variances, so the correlations and the long-run level stay those of Sigma."""
    scale = np.ones((stages, len(risky)))
    scale[:, risky] = np.sqrt([garch_stage_variances(f, stages) / (DAYS_PER_MONTH * f["vbar"]) for f in fits]).T
    return Sigma * scale[:, :, None] * scale[:, None, :]

def tree_inputs(prices, close):
    """The tree's inputs at a cutoff: m (mu), Sigma, Sigmas (GARCH stage covariances), the GARCH fits, Z and past
    (fhs.residuals) and risky."""
    risky = risky_assets(prices)
    mu, Sigma = estimates(prices, close)
    Sigmas, fits = garch_covariances(prices, close, Sigma, T)
    Z, past = fhs.residuals(window_returns(prices, close), fits)
    return {"m": mu, "Sigma": Sigma, "Sigmas": Sigmas, "fits": fits, "Z": Z, "past": past, "risky": risky}

def run(prices, strategies, decisions, c=C, payouts=None):
    """Run every strategy from cash (wealth 1.0) over the decisions.

    strategies: {name: factory(Q, c, risky) -> strategy}, or factory(Q, c, risky, impact) with impact costs.
    payouts: per decision, the share of wealth paid out before its trade; the wealth Series is then per unit of the fund.
    Returns (wealth, log): per model a daily wealth Series up to the last decision's stage end, and one DataFrame row
    per rebalance (weights before and after, turnover, costs in wealth units).
    """
    rows = trade_days(prices, bounds(decisions))
    end = rows[len(decisions)]
    assert rows[0] >= 1 and rows[-1] < len(prices), "prices do not cover the decisions and the lookahead"
    assert prices.iloc[rows[0]:rows[-1] + 1].notna().all().all(), "missing prices"
    Q, P, N, risky = quarterly_returns(prices, decisions), prices.values, prices.shape[1], risky_assets(prices)
    impact = impact_coefficients(prices, decisions)
    assert impact is None or not risky.all(), "impact costs need a risk-free asset to hold the solver residual"
    wealth, logs = {}, []
    for name, make in strategies.items():
        strategy, h = make(Q, c, risky) if impact is None else make(Q, c, risky, impact), np.zeros(N)
        w_now, values, units = 1.0, [1.0], 1.0
        for k in range(len(decisions)):
            a, b = rows[k], rows[k + 1]
            after = np.asarray(strategy(k, h.copy(), w_now), float)
            assert after.min() >= 0 and after[risky].max() <= MAX_SHARE * after.sum() + 1e-6, f"{name}: cap/long-only at {k}"
            cost = c * np.abs(after - h)[risky].sum()
            extra = {}
            share = 0 if payouts is None else payouts[k]
            left, units = w_now * (1 - share), units * (1 - share)  # what the trade and its costs may use
            if impact is None:
                assert np.isclose(after.sum() + cost, left, rtol=1e-7), f"{name}: budget at {k}"
            else:
                # the barrier solver leaves a small budget residual, settled in the risk-free asset at no cost
                # (positive: unspent; negative: overspent within tolerance, seen up to 1.7e-5 of wealth, guard 1e-4)
                extra = {"impact": (impact[k] / (w_now / fund_wealth(w_now)) * (after - h) ** 2).sum()}
                cost += extra["impact"]
                extra["unspent"] = left - after.sum() - cost
                assert extra["unspent"] >= -1e-4 * w_now, f"{name}: budget at {k}, overspent by {-extra['unspent']}"
                if extra["unspent"] >= 0 or after[~risky].sum() >= -extra["unspent"]:
                    after[~risky] += extra["unspent"] / (~risky).sum()
                else:  # too little in the risk-free asset to cover an overspend: every holding gives up its share
                    after *= 1 + extra["unspent"] / after.sum()
            logs.append({"date": prices.index[a], "model": name, "wealth before": w_now, "wealth after costs": after.sum(),
                         "turnover": np.abs(after - h).sum() / w_now, "cost": cost, **extra,
                         **{("weights_before", t): x for t, x in zip(prices.columns, h / w_now)},
                         **{("weights_after", t): x for t, x in zip(prices.columns, after / after.sum())}})
            path = P[a + 1:b + 1] / P[a] * after  # dollar holdings on each day of the stage
            values += list(path.sum(axis=1) / units)
            h, w_now = path[-1], path[-1].sum()
        wealth[name] = pd.Series(values, index=prices.index[rows[0]:end + 1], name=name)
    assert len({(w.index[0], w.index[-1], len(w)) for w in wealth.values()}) == 1
    assert all(w.iloc[0] == 1 for w in wealth.values())
    log = pd.DataFrame(logs)
    log.columns = pd.MultiIndex.from_tuples([col if isinstance(col, tuple) else (col, "") for col in log.columns])
    return wealth, log

def part(wealth, log, start=None, end=None):
    """A run cut to [start's trade close, end's trade close] (None: its first or last day) and rebased to wealth 1 at
    its first day: the same policy over a sub-period, not re-run. The log keeps the trades made from the first close on
    and before the last one, whose trade belongs to the next stage."""
    first = wealth.index[0] if start is None else wealth.index[wealth.index.searchsorted(start)]
    last = wealth.index[-1] if end is None else wealth.index[wealth.index.searchsorted(end)]
    w = wealth[(wealth.index >= first) & (wealth.index <= last)]
    lg = log[(log[("date", "")] >= first) & (log[("date", "")] < last)]
    return w / w.iloc[0], lg

def measured(wealth, log, first):
    """A run cut at the trade close `first` (the measured part of a run with a warm-up): the daily wealth from that close
    on and the log of the trades made there and later, both rebased so that the wealth is 1 at that close."""
    base = wealth[first]
    log = log[log[("date", "")] >= first].copy()
    for col in ("wealth before", "wealth after costs", "cost", "impact", "unspent"):
        if (col, "") in log:
            log[(col, "")] /= base
    return wealth[wealth.index >= first] / base, log
