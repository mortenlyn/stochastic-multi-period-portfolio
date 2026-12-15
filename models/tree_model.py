import itertools

import gurobipy as gp
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB

from evaluation.config import MAX_SHARE

_ENV = []


def env():
    """One silent Gurobi environment per process."""
    if not _ENV:
        e = gp.Env(empty=True)
        e.setParam("OutputFlag", 0)
        e.start()
        _ENV.append(e)
    return _ENV[0]


def per_node(D, N, columns, values=None):
    """Sparse (D x len(columns)) map summing flat (node*N + asset) entries per node, weighted by values."""
    columns = np.asarray(columns)
    return sp.csr_matrix((np.ones(len(columns)) if values is None else values, (columns // N, np.arange(len(columns)))),
                         shape=(D, len(columns)))


def solve(tree, h, c, lam, risky, cost_weight=1, max_share=MAX_SHARE, time_limit=600, params=None, payout=None):
    """Solve the multi-period mean-variance model on tree (fhs.tree's layout; kappa per decision node).

    Maximises expected gains - cost_weight * expected costs - sum_m pi_m * lam_m * x_m' Sigma_m x_m, with one holding
    per decision node and asset. The budget pays costs in full. h: holdings before the first trade at wealth 1 (zeros:
    from cash). c: proportional cost of a risky trade. lam: one number or one per decision node. risky: mask of the
    risky assets (the T-bill trades free and is never capped). max_share: cap of a risky asset. payout: per decision
    node, the share of wealth on arrival paid out before its trade. Barrier, loosened step by step when a solve does not
    converge; time_limit seconds per attempt; params: extra Gurobi parameters. A one-stage tree is the cost-aware
    one-period model."""
    parent, prob, g = tree["parent"], tree["prob"], tree["g"]
    D, N = len(tree["Sigma"]), g.shape[1]
    lam, share = np.broadcast_to(lam, D), np.broadcast_to(max_share, N)
    model = gp.Model(env=env())
    x = model.addMVar(D * N, lb=np.zeros(D * N), ub=np.full(D * N, GRB.INFINITY))
    d = model.addMVar(D * N, lb=-GRB.INFINITY)
    # trades: d_m - x_m + (1 + g_m)*x_p(m) = 0 below the root, d_0 - x_0 = -h
    later = np.arange(N, D * N)
    carry = sp.csr_matrix((1 + g[later // N, later % N], (later, parent[later // N] * N + later % N)), shape=(D * N,) * 2)
    model.addConstr(d - x + carry @ x == np.r_[-np.asarray(h, float), np.zeros((D - 1) * N)])
    # costs per node: c*a with a >= |d| on the risky trades, kappa*z with z >= d^2 where kappa > 0
    spent = per_node(D, N, np.arange(D * N)) @ d
    weighted = []
    if c:
        trades = np.flatnonzero(np.tile(risky, D))
        a = model.addMVar(len(trades))
        model.addConstr(a >= d[trades])
        model.addConstr(a >= -d[trades])
        spent = spent + c * per_node(D, N, trades) @ a
        weighted.append(c * (prob[trades // N] @ a))
    kappa = tree["kappa"].ravel()
    impact = np.flatnonzero(kappa > 0)
    if len(impact):
        z = model.addMVar(len(impact))
        model.addConstr(d[impact] * d[impact] <= z)
        spent = spent + per_node(D, N, impact, kappa[impact]) @ z
        weighted.append((prob[impact // N] * kappa[impact]) @ z)
    budget = np.r_[float(not np.any(h)), np.zeros(D - 1)]
    if payout is not None:  # below the root the node's wealth on arrival is linear in its parent's holdings; the root's is 1
        spent = spent + sp.diags(np.asarray(payout, float)) @ per_node(D, N, np.arange(D * N)) @ carry @ x
        budget[0] -= payout[0]
    model.addConstr(spent <= budget)
    # cap: x_mi <= share_i * sum_j x_mj for the risky assets
    capped = np.flatnonzero(np.tile(risky & (share < 1), D))
    if len(capped):
        total = sp.csr_matrix((np.ones(len(capped) * N), (np.repeat(np.arange(len(capped)), N),
                                                           ((capped // N)[:, None] * N + np.arange(N)).ravel())),
                              shape=(len(capped), D * N))
        model.addConstr(x[capped] - sp.diags(share[capped % N]) @ total @ x <= 0)
    # objective: expected gains, weighted costs, risk
    gains = np.zeros((D, N))
    np.add.at(gains, parent[1:], prob[1:, None] * g[1:])
    # risk: one cone per decision node, t_m >= ||L_m'x_m||^2 with L_m the Cholesky factor of Sigma_m's risky block
    objective = gains.ravel() @ x
    rows = [m for m in range(D) if lam[m] * prob[m] > 0]
    if rows:
        Nr = int(risky.sum())
        L = [np.linalg.cholesky(tree["Sigma"][m][np.ix_(risky, risky)]) for m in rows]
        pick = sp.csr_matrix((np.ones(len(rows) * Nr), (np.arange(len(rows) * Nr),
                                                        (np.array(rows)[:, None] * N + np.flatnonzero(risky)).ravel())),
                             shape=(len(rows) * Nr, D * N))
        y = model.addMVar(len(rows) * Nr, lb=-GRB.INFINITY)
        model.addConstr(y == sp.block_diag([l.T for l in L], format="csr") @ pick @ x)
        t = model.addMVar(len(rows))
        for j in range(len(rows)):
            model.addConstr(y[j * Nr:(j + 1) * Nr] @ y[j * Nr:(j + 1) * Nr] <= t[j])
        objective = objective - (prob[rows] * lam[rows]) @ t
    for term in weighted:
        objective = objective - cost_weight * term
    model.setObjective(objective, GRB.MAXIMIZE)
    # one thread: every heavy use runs one solve per worker process, several at a time
    model.Params.Method, model.Params.FeasibilityTol, model.Params.TimeLimit, model.Params.Threads = 2, 1e-9, time_limit, 1
    seconds = 0
    for focus, tolerance, aggregate in itertools.product((3, 0), (1e-9, 1e-8, 1e-7), (1, 0)):
        model.Params.NumericFocus, model.Params.BarQCPConvTol, model.Params.Aggregate = focus, tolerance, aggregate
        for name, setting in (params or {}).items():
            model.setParam(name, setting)
        model.reset()
        model.optimize()
        seconds += model.Runtime
        if model.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT):
            break
    status = "optimal" if model.Status == GRB.OPTIMAL else "time_limit" if model.Status == GRB.TIME_LIMIT else model.Status
    if status != "optimal":
        return {"status": status, "seconds": seconds}
    X = x.X.reshape(D, N)
    return {"status": status, "objective": value(tree, h, X, c, lam, risky, cost_weight),
            "trade": np.maximum(X[0], 0), "x": X, "violation": max(model.ConstrVio, model.BoundVio), "seconds": seconds}


def value(tree, h, X, c, lam, risky, cost_weight=1):
    """The model's objective at holdings X (decision nodes x assets); barrier leaves slack in the cones, so ObjVal
    understates it slightly."""
    parent, prob, g = tree["parent"], tree["prob"], tree["g"]
    D = len(X)
    carried = (1 + g[1:]) * X[parent[1:]]  # holdings on arrival at every node below the root
    d = X - np.r_[np.asarray(h, float)[None], carried[:D - 1]]
    cost = c * np.abs(d[:, risky]).sum(axis=1) + (tree["kappa"] * d ** 2).sum(axis=1)
    risk = np.einsum("mi,mij,mj->m", X, tree["Sigma"], X)
    return (prob[1:] * (g[1:] * X[parent[1:]]).sum(axis=1)).sum() - cost_weight * prob[:D] @ cost \
        - (prob[:D] * np.broadcast_to(lam, D)) @ risk
