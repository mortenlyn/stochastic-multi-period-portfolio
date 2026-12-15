import functools

import numpy as np

from evaluation.config import DAYS_PER_MONTH as DAYS
from scenario_generation import fhs

K = 3
STATE = {}  # this process's run: "world" and "filtered" (days x K, a DataFrame on the path's dates); set by the job


def best_hmm(X, starts=10):
    """(log likelihood, model, state order) of a K-state Gaussian HMM with full covariances on X (days x series): the
    best of the `starts` fits that converged (no iteration cap reached, likelihood not falling at the last step), its
    states ordered by their variance (0 calm, 1 middle, 2 stress)."""
    from hmmlearn.hmm import GaussianHMM

    best = None
    for seed in range(starts):
        h = GaussianHMM(K, covariance_type="full", n_iter=2000, tol=1e-3, random_state=seed).fit(X)
        mon = h.monitor_
        if mon.iter >= h.n_iter or (len(mon.history) >= 2 and mon.history[-1] < mon.history[-2]):
            continue
        loglik = h.score(X)
        if best is None or loglik > best[0]:
            best = (loglik, h)
    assert best is not None, "no HMM fit converged"
    loglik, h = best
    return loglik, h, np.argsort([np.trace(c) for c in h.covars_])


def world_of_fit(returns, mu, cov, A, loglik):
    """A world's regime part: names, mu (K x N daily mean log returns), cov (K x N x N), A (K x K daily transitions, row
    = from), start (stationary distribution), loglik and window."""
    values, vectors = np.linalg.eig(A.T)
    start = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    return dict(names=list(returns.columns), mu=mu, cov=cov, A=A, start=start / start.sum(), loglik=loglik,
                window=(str(returns.index[0].date()), str(returns.index[-1].date())))


def fit(returns, starts=10):
    """The regime part of a world from daily log returns (days x assets, columns sorted): a joint HMM on the assets."""
    assert list(returns.columns) == sorted(returns.columns), "the assets must be sorted"
    loglik, h, order = best_hmm(returns.values, starts)
    return world_of_fit(returns, h.means_[order], h.covars_[order], h.transmat_[np.ix_(order, order)], loglik)


def fit_on_market(returns, starts=10):
    """The regime part of a world whose regimes are the equal-weight market's: an HMM on the mean of the assets' daily
    log returns gives the regimes and A; each regime's asset moments are the returns weighted by its smoothed
    probabilities (the HMM's M-step on the assets)."""
    assert list(returns.columns) == sorted(returns.columns), "the assets must be sorted"
    X = returns.values
    market = X.mean(axis=1, keepdims=True)
    loglik, h, order = best_hmm(market, starts)
    w = h.predict_proba(market)[:, order]
    w = w / w.sum(axis=0)
    mu = w.T @ X
    cov = np.array([(w[:, [k]] * (X - mu[k])).T @ (X - mu[k]) for k in range(K)])
    return world_of_fit(returns, mu, cov, h.transmat_[np.ix_(order, order)], loglik)


def prepared(world):
    """world with its Cholesky factors, which draw() and simulate() read."""
    return {**world, "chol": np.linalg.cholesky(world["cov"])}


def simulate(world, days, generator):
    """A path of `days` days: (daily log returns, days x N; the regime of each day), the first regime drawn from the
    stationary distribution."""
    cum, u = np.cumsum(world["A"], axis=1), generator.random(days)
    s = np.empty(days, int)
    s[0] = generator.choice(K, p=world["start"])
    for t in range(1, days):
        s[t] = min(np.searchsorted(cum[s[t - 1]], u[t]), K - 1)
    z = generator.standard_normal((days, len(world["names"])))
    return world["mu"][s] + np.einsum("tij,tj->ti", world["chol"][s], z), s


def filtered(world, x):
    """P(regime of day t | the log returns of days up to t), every day: the forward recursion with the world's own
    parameters, starting from its stationary distribution."""
    from scipy.stats import multivariate_normal

    log_b = np.column_stack([multivariate_normal(world["mu"][k], world["cov"][k]).logpdf(x) for k in range(K)])
    f, prior = np.empty_like(log_b), world["start"]
    for t in range(len(x)):
        a = np.log(np.maximum(prior, 1e-300)) + log_b[t]
        a = np.exp(a - a.max())
        f[t] = a / a.sum()
        prior = f[t] @ world["A"]
    return f


def counts(prev, A, days):
    """Over `days` days after a day with regime distribution prev: every combination of days spent in each regime and
    last day's regime with probability above 1e-13 (renormalised), as (n: M x K, last: M, p: M)."""
    assert K == 3
    P = np.zeros((days + 1, days + 1, K))  # P[n0, n1, k]: n0 and n1 days in regimes 0 and 1 so far, today in k
    first = prev @ A
    for k in range(K):
        P[int(k == 0), int(k == 1), k] = first[k]
    for _ in range(days - 1):
        flow, Q = P @ A, np.zeros_like(P)  # flow[n0, n1, j]: today in j, not yet counted
        Q[1:, :, 0] = flow[:-1, :, 0]
        Q[:, 1:, 1] = flow[:, :-1, 1]
        Q[:, :, 2] = flow[:, :, 2]
        P = Q
    n0, n1, last = np.nonzero(P > 1e-13)
    p = P[n0, n1, last]
    return np.column_stack([n0, n1, days - n0 - n1]), last, p / p.sum()


def moments(world, n, p):
    """Mean (N) and covariance (N x N) of the simple returns over the count combinations n with probabilities p."""
    m = n @ world["mu"]
    V = np.einsum("mk,kij->mij", n, world["cov"])
    a = m + np.einsum("mii->mi", V) / 2  # log E[1 + R | n]
    mean = p @ np.exp(a)
    second = np.einsum("m,mij->ij", p, np.exp(a[:, :, None] + a[:, None, :] + V))
    return mean - 1, second - np.outer(mean, mean)


def draw(world, n, last, p, size, generator):
    """size draws of (simple return, last day's regime): counts and last regime from (n, last, p), then the log return
    n*mu + sum_k sqrt(n_k)*L_k*z_k given the counts."""
    pick = generator.choice(len(p), size=size, p=p)
    z = generator.standard_normal((size, K, len(world["names"])))
    x = n[pick] @ world["mu"] + np.einsum("sk,kij,skj->si", np.sqrt(n[pick]), world["chol"], z)
    return np.expm1(x), last[pick]


def law(world, prev, days):
    """(n, last, p, mean, covariance) of a stage of `days` days after a day with regime distribution prev."""
    n, last, p = counts(prev, world["A"], days)
    return (n, last, p, *moments(world, n, p))


@functools.lru_cache(maxsize=None)
def _law_in(key, regime, days):
    """law() after a day in a known regime, cached per world (key = its window and loglik)."""
    return law(STATE["world"], np.eye(K)[regime], days)


def at_close(inputs, close, prices):
    """The regime distribution on the trade day: the probabilities filtered up to the close moved one day on."""
    return STATE["filtered"].loc[close].values @ STATE["world"]["A"]


def tree(inputs, branching, generator, months=None, forecast=None):
    """The regime tree at a decision, in fhs.tree's layout. forecast: at_close()'s regime distribution. A node's children
    are drawn from its stage's law given its regime and corrected to the law's mean and covariance (also the node's
    Sigma); a child's regime is its last day's. A node's impact factor is sqrt(its regime's daily variance / the root's
    mixed one)."""
    world, months = STATE["world"], months or (1,) * len(branching)
    risky = inputs["risky"]
    rf = inputs["m"][~risky].sum()
    key = (world["window"], world["loglik"])
    root_var = forecast @ np.einsum("kii->ki", world["cov"])
    parent, depth_of, prob, g, regime = [-1], [0], [1.0], [np.zeros(len(risky))], [None]
    covs, factors, level = [], [], [0]
    for depth, (B, stage) in enumerate(zip(branching, months)):
        days, nxt = DAYS * stage, []
        for node in level:
            r = regime[node]
            n, last, p, mean, C = law(world, forecast, days) if r is None else _law_in(key, r, days)
            full = np.zeros((len(risky),) * 2)
            full[np.ix_(risky, risky)] = C
            covs.append(full)
            factor = np.ones(len(risky))
            factor[risky] = np.sqrt((root_var if r is None else np.diag(world["cov"][r])) / root_var)
            factors.append(factor)
            X, ends = draw(world, n, last, p, B, generator)
            G = fhs.correct(X, mean, C)
            for j in range(B):
                child = np.zeros(len(risky))
                child[risky], child[~risky] = G[j], rf * stage
                parent.append(node)
                depth_of.append(depth + 1)
                prob.append(prob[node] / B)
                g.append(child)
                regime.append(int(ends[j]))
                nxt.append(len(parent) - 1)
        level = nxt
    return {"parent": np.array(parent), "depth": np.array(depth_of), "prob": np.array(prob), "g": np.array(g),
            "Sigma": np.array(covs), "factor": np.array(factors), "months": np.cumsum(months)}


def mean_path(inputs, branching, generator, months=None, forecast=None):
    """tree() without uncertainty: one path in tree()'s layout whose inputs are the expected values of tree()'s nodes at
    their depth. The root is tree()'s. Below it each stage's return, Sigma and impact factor are the laws after each
    regime weighted by the regime's probability on the day before the stage. branching and generator are not used."""
    world, months = STATE["world"], months or (1,) * len(branching)
    risky = inputs["risky"]
    rf = inputs["m"][~risky].sum()
    key = (world["window"], world["loglik"])
    root_var = forecast @ np.einsum("kii->ki", world["cov"])
    g, covs, factors, dist = [np.zeros(len(risky))], [], [], forecast
    for depth, stage in enumerate(months):
        days = DAYS * stage
        weights, laws = ([1.0], [law(world, forecast, days)]) if depth == 0 else \
            (dist, [_law_in(key, r, days) for r in range(K)])
        full = np.zeros((len(risky),) * 2)
        full[np.ix_(risky, risky)] = sum(w * lw[4] for w, lw in zip(weights, laws))
        covs.append(full)
        factor = np.ones(len(risky))
        if depth:
            factor[risky] = sum(dist[r] * np.sqrt(np.diag(world["cov"][r]) / root_var) for r in range(K))
        factors.append(factor)
        step = np.zeros(len(risky))
        step[risky], step[~risky] = sum(w * lw[3] for w, lw in zip(weights, laws)), rf * stage
        g.append(step)
        dist = sum(w * np.bincount(lw[1], weights=lw[2], minlength=K) for w, lw in zip(weights, laws))
    T = len(months)
    return {"parent": np.arange(-1, T), "depth": np.arange(T + 1), "prob": np.ones(T + 1), "g": np.array(g),
            "Sigma": np.array(covs), "factor": np.array(factors), "months": np.cumsum(months)}


def verify(world, generator, draws=20000):
    """Asserts that the law matches a direct simulation of the world for stages of one and three months after each
    regime: day counts against counts(), draw()'s mean and covariance against moments(). Prints the largest gaps."""
    cum = np.cumsum(world["A"], axis=1)
    for months in (1, 3):
        days = DAYS * months
        for k in range(K):
            s, seen = np.full(draws, k), np.zeros((draws, K))
            for _ in range(days):
                u = generator.random(draws)
                s = np.minimum((u[:, None] > cum[s]).sum(axis=1), K - 1)
                seen[np.arange(draws), s] += 1
            n, last, p, mean, C = law(world, np.eye(K)[k], days)
            expected = p @ n
            se = seen.std(axis=0) / np.sqrt(draws) + 1e-9
            assert (np.abs(seen.mean(axis=0) - expected) < 5 * se + 1e-6).all(), \
                f"day counts after regime {k}, {months} months: {seen.mean(axis=0)} against {expected}"
            X, _ = draw(world, n, last, p, draws, generator)
            gap = np.abs(X.mean(axis=0) - mean) / (X.std(axis=0) / np.sqrt(draws))
            assert gap.max() < 5, f"mean after regime {k}, {months} months: {gap.max():.1f} standard errors"
            rel = np.linalg.norm(np.cov(X.T) - C) / np.linalg.norm(C)
            assert rel < 0.05, f"covariance after regime {k}, {months} months: {rel:.3f} relative"
            print(f"  regime {k}, {months} month(s): counts {np.round(expected, 2)}, mean gap {gap.max():.2f} se, "
                  f"covariance gap {rel:.4f}", flush=True)
