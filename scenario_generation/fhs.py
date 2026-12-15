import hashlib

import numpy as np
import pandas as pd

from build_data.estimates import garch_variances
from evaluation.config import DAYS_PER_MONTH as DAYS, IMPACT_DAYS


def rng(*key):
    """Generator seeded from a stable hash of key: the same tree in every process, unlike Python's salted hash()."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "little"))


def residuals(returns, fits):
    """Standardized residuals Z (days where every asset has a return x assets) and the squared demeaned returns of the
    last IMPACT_DAYS days. returns: daily risky returns of the estimation window; fits: one garch() fit per column."""
    eps, z = {}, {}
    for (name, r), f in zip(returns.items(), fits):
        e = r.dropna() - r.dropna().mean()
        eps[name], z[name] = e, e / np.sqrt(garch_variances(e.values ** 2, f["vbar"], f["alpha"], f["beta"]))
    past = pd.DataFrame(eps).iloc[-IMPACT_DAYS:]
    assert not past.isna().any().any(), "a risky asset has no return in the impact window"
    return pd.DataFrame(z).dropna().values, past.values ** 2


def params(fits):
    """(omega, alpha, beta, vbar) per asset from garch() fits."""
    alpha, beta, vbar = (np.array([f[p] for f in fits]) for p in ("alpha", "beta", "vbar"))
    return vbar * (1 - alpha - beta), alpha, beta, vbar


def stage_variances(fits, state, days, skip=0):
    """Per asset, the expected sum of daily variances over the `days` days after `skip` days, from state, the variance
    of the next day."""
    _, alpha, beta, vbar = params(fits)
    k = np.arange(skip + 1, skip + days + 1)[:, None]
    return (vbar + (alpha + beta) ** (k - 1) * (state - vbar)).sum(axis=0)


def simulate(Z, fits, drift, state, days, skip, generator):
    """Daily paths from state (paths x assets): every day a whole residual row is drawn and the variance follows the
    GARCH recursion. Returns the compounded return over the last `days` days (the first `skip` are discarded), the
    variance of every simulated day and the variance of the day after the last."""
    omega, alpha, beta, _ = params(fits)
    s, growth = state.copy(), np.ones_like(state)
    variances = np.empty((len(state), skip + days, state.shape[1]))
    for day in range(skip + days):
        eps = np.sqrt(s) * Z[generator.integers(len(Z), size=len(s))]
        variances[:, day] = s
        if day >= skip:
            growth *= 1 + drift + eps
        s = omega + alpha * eps ** 2 + beta * s
    return growth - 1, variances, s


def sqrt_psd(C, power=0.5):
    """C^power for a symmetric positive definite C (symmetric root)."""
    values, vectors = np.linalg.eigh(C)
    return (vectors * values ** power) @ vectors.T


def regular(S):
    """Whether a covariance is invertible to working precision (smallest eigenvalue above 1e-10 times the largest)."""
    v = np.linalg.eigvalsh(S)
    return v[0] > 1e-10 * v[-1]


def correct(X, mean, C):
    """Equally likely children X (children x assets) moved to mean and, when their covariance S is regular, to covariance
    C exactly: mean + (X - mean(X)) * S^(-1/2) * C^(1/2); otherwise to mean and each variance (Hoyland, Kaut & Wallace
    2003)."""
    Xc = X - X.mean(axis=0)
    if len(X) > X.shape[1]:
        S = Xc.T @ Xc / len(X)
        if regular(S):
            return mean + Xc @ sqrt_psd(S, -0.5) @ sqrt_psd(C)
    return mean + Xc * np.sqrt(np.diag(C) / (Xc ** 2).mean(axis=0))


def target_cov(Sigma, fits, state, days, skip):
    """Covariance of a stage of `days` days from state: Sigma's correlations, each asset's standard deviation scaled by
    sqrt(v / (days * vbar)), v its expected variance over the stage."""
    vbar = params(fits)[3]
    d = np.sqrt(stage_variances(fits, state, days, skip) / (days * vbar))
    return Sigma * (days / DAYS) * np.outer(d, d)


def tree(inputs, branching, generator, months=None):
    """A scenario tree at one decision by filtered historical simulation with GARCH(1,1) variances.

    inputs: backtest.tree_inputs; branching: children per node at each depth; months: each stage's length in months
    (default one each). Each node's children are corrected to the stage's mean and the covariance of its state. A
    decision node's impact factor is sqrt(mean daily variance over the IMPACT_DAYS days before its trade / that before
    the cutoff). Returns node arrays in breadth-first order (parent, depth, prob, g: the stage return on arrival) and per
    decision node Sigma and factor."""
    months = months or (1,) * len(branching)
    risky = inputs["risky"]
    N, fits = len(risky), inputs["fits"]
    m, rf = inputs["m"][risky], inputs["m"][~risky].sum()
    Sigma, past = inputs["Sigma"][np.ix_(risky, risky)], inputs["past"]
    nodes = [{"parent": -1, "depth": 0, "prob": 1.0, "g": np.zeros(N), "state": np.array([f["next"] for f in fits]),
              "window": past}]
    covs, factors = [], []
    level = [0]
    for depth, (B, stage) in enumerate(zip(branching, months)):
        days, skip = DAYS * stage, int(depth == 0)
        nxt = []
        for n in level:
            node = nodes[n]
            C = target_cov(Sigma, fits, node["state"], days, skip)
            full = np.zeros((N, N))
            full[np.ix_(risky, risky)] = C
            covs.append(full)
            factor = np.ones(N)
            factor[risky] = np.sqrt(node["window"].mean(axis=0) / past.mean(axis=0))
            factors.append(factor)
            start = np.tile(node["state"], (B, 1))
            X, var, after = simulate(inputs["Z"], fits, m / DAYS, start, days, skip, generator)
            G = correct(X, m * stage, C)
            for j in range(B):
                g = np.zeros(N)
                g[risky], g[~risky] = G[j], rf * stage
                nodes.append({"parent": n, "depth": depth + 1, "prob": node["prob"] / B, "g": g, "state": after[j],
                              "window": np.r_[node["window"], var[j]][-IMPACT_DAYS:]})
                nxt.append(len(nodes) - 1)
        level = nxt
    return {"parent": np.array([n["parent"] for n in nodes]), "depth": np.array([n["depth"] for n in nodes]),
            "prob": np.array([n["prob"] for n in nodes]), "g": np.array([n["g"] for n in nodes]),
            "Sigma": np.array(covs), "factor": np.array(factors), "months": np.cumsum(months)}
