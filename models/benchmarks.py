import itertools

import numpy as np
import pyomo.environ as pyo
from scipy.optimize import brentq, minimize_scalar

from models.plainMarkovitz import model as markowitz


def solve(inst, require_optimal=True, time_limit=None, warmstart=False):
    """Solve a Pyomo instance to proven optimality (MIP gap 0) and return the termination condition.
    require_optimal=False only reports the status; warmstart passes the current values as a MIP start."""
    solver = pyo.SolverFactory("gurobi")
    solver.options["MIPGap"] = 0
    solver.options["FeasibilityTol"] = 1e-9  # bound violations like w = -2.5e-6 otherwise pass as feasible
    if time_limit is not None:
        solver.options["TimeLimit"] = time_limit
    if hasattr(inst, "impact0") and any(pyo.value(inst.impact0[i]) for i in inst.I):
        # impact costs make the budget rows quadratic (a convex QCP solved by barrier). Tolerance, NumericFocus and
        # presolve aggregation are loosened step by step until a solve is optimal; solves without impact are unchanged
        for focus, tolerance, aggregate in itertools.product((3, 0), (1e-9, 1e-8, 1e-7), (1, 0)):
            solver.options["NumericFocus"] = focus
            solver.options["BarQCPConvTol"] = tolerance
            solver.options["Aggregate"] = aggregate
            status = solver.solve(inst, warmstart=warmstart, load_solutions=False)
            if status.solver.termination_condition == pyo.TerminationCondition.optimal:
                inst.solutions.load_from(status)
                return status.solver.termination_condition
        assert not require_optimal, status.solver.termination_condition
        return status.solver.termination_condition
    status = solver.solve(inst, warmstart=warmstart).solver.termination_condition
    assert status == pyo.TerminationCondition.optimal or not require_optimal, status
    return status


def nonnegative(w):
    """Holdings from the solver with noise like -1e-10 removed; anything more negative is a real error."""
    w = np.asarray(w, dtype=float)
    assert w.min() > -1e-8, w.min()
    return np.maximum(w, 0)


def rebalance_to_equal(h, c, impact=None, wealth=None):
    """Wealth left after rebalancing holdings h to equal weights, net of proportional and impact costs (from cash:
    h = 0 and wealth given)."""
    wealth = h.sum() if wealth is None else wealth
    k = 0 if impact is None else impact

    def f(W):
        return W + c * np.abs(W / len(h) - h).sum() + (k * (W / len(h) - h) ** 2).sum() - wealth

    low = 0 if f(0) < 0 else minimize_scalar(f, bounds=(0, wealth), method="bounded").x
    return brentq(f, low, wealth)


def markowitz_trade(h, mu, Sigma, lambda_risk, c, risky=None, impact=None):
    """Holdings after one single-period Markowitz re-solve from holdings h (zeros = from cash, wealth 1).
    risky: False for a risk-free asset, which trades without cost and is exempt from the position cap (default: all
    risky). impact (N,): impact coefficients, paid in the budget like c (default none)."""
    N = len(mu)
    risky = np.ones(N, bool) if risky is None else risky
    d = pyo.DataPortal()
    d["N"] = {None: N}
    d["lambda_risk"] = {None: lambda_risk}
    d["R"] = {i + 1: mu[i] for i in range(N)}
    d["Sigma"] = {(i + 1, j + 1): Sigma[i, j] for i in range(N) for j in range(N)}
    d["c"] = {i + 1: c if risky[i] else 0 for i in range(N)}
    if not risky.all():  # the risky assets keep the model's default cap
        d["max_share"] = {i + 1: 1 for i in range(N) if not risky[i]}
    d["initialw"] = {i + 1: h[i] for i in range(N)}
    if impact is not None and impact.any():
        d["impact0"] = {i + 1: impact[i] for i in range(N)}
        if not risky.all():
            d["sos_split"] = {None: False}
    inst = markowitz.create_instance(d)
    solve(inst)
    return nonnegative([inst.w0[i + 1].value for i in range(N)])
