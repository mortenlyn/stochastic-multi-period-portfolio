import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from build_data.estimates import monthly_returns
from evaluation import backtest
from evaluation.config import DAYS_PER_MONTH, ESTIMATION_MONTHS

TAIL = 0.2  # the share of the months in each tail group


def groups(r, tail=TAIL):
    """Per month 0, 1 or 2 by the rank of r: lowest round(tail*n), middle, highest round(tail*n); ties by order."""
    rank = np.argsort(np.argsort(r, kind="stable"), kind="stable")
    k = round(tail * len(r))
    return (rank >= k).astype(int) + (rank >= len(r) - k)


def estimate(prices, close, months=ESTIMATION_MONTHS, tail=TAIL):
    """The state law at an information cutoff from prices up to close: g (3 x risky assets), P (3 x 3), shares,
    Sigma (3 x risky x risky, monthly, Ledoit-Wolf), Sigma_bar (over every month) and state (the last month's group).
    The state is the group of the last month's equal-weight return."""
    names = prices.columns[backtest.risky_assets(prices)]
    R = monthly_returns(prices, names, close, months)[names]
    s = groups(R.mean(axis=1).values, tail)
    counts = np.zeros((3, 3))
    np.add.at(counts, (s[:-1], s[1:]), 1)
    daily = backtest.window_returns(prices, close)[names]
    period = daily.index.to_period("M")
    after = pd.Series(s[:-1], index=R.index[1:].to_period("M")).reindex(period).values  # the month before's group
    inside = period.isin(R.index.to_period("M"))

    def cov(days):
        return DAYS_PER_MONTH * LedoitWolf().fit(daily.values[days]).covariance_

    return {"g": np.array([R.values[s == j].mean(axis=0) for j in range(3)]), "P": counts / counts.sum(axis=1, keepdims=True),
            "shares": np.bincount(s, minlength=3) / len(s), "Sigma": np.array([cov(after == j) for j in range(3)]),
            "Sigma_bar": cov(inside), "state": int(s[-1])}


def tree(inputs, branching, generator=None, months=None, forecast=None, variant="d"):
    """A tree in fhs.tree's layout from forecast, estimate()'s law: monthly stages, three children per node whatever
    branching holds. variant: "a" i.i.d. transitions and Sigma_bar, "b" i.i.d. and Sigma_s, "c" P and Sigma_bar, "d" P
    and Sigma_s. generator is not used."""
    months = months or (1,) * len(branching)
    assert set(months) == {1}, "the state law is monthly"
    risky, law = inputs["risky"], forecast
    P = law["P"] if variant in "cd" else np.tile(law["shares"], (3, 1))
    S = law["Sigma"] if variant in "bd" else np.repeat(law["Sigma_bar"][None], 3, axis=0)
    parent, state, prob, depth = [-1], [law["state"]], [1.0], [0]
    level = [0]
    for d in range(len(months)):
        level_next = []
        for n in level:
            for j in range(3):
                prob.append(prob[n] * P[state[n], j])
                parent.append(n)
                state.append(j)
                depth.append(d + 1)
                level_next.append(len(parent) - 1)
        level = level_next
    D, N, state = len(parent) - len(level), len(risky), np.array(state)
    g = np.zeros((len(parent), N))
    g[1:, risky], g[1:, ~risky] = law["g"][state[1:]], inputs["m"][~risky].sum()
    full, factor = np.zeros((3, N, N)), np.ones((3, N))
    for k in range(3):
        full[k][np.ix_(risky, risky)] = S[k]
        factor[k, risky] = np.sqrt(np.diag(S[k]) / np.diag(S[law["state"]]))
    return {"parent": np.array(parent), "depth": np.array(depth), "prob": np.array(prob), "g": g,
            "Sigma": full[state[:D]], "factor": factor[state[:D]], "months": np.cumsum(months), "state": state}
