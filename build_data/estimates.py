import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter


def month_end(prices, close):
    """close as a Timestamp, asserted to be the last trading day of its month in prices."""
    close = pd.Timestamp(close)
    later = prices.index[prices.index > close]
    assert prices.index[prices.index <= close][-1] == close, "close is not a trading day"
    assert not len(later) or later[0].month != close.month, "close is not the last trading day of its month"
    return close


def monthly_returns(prices, tickers, trade_close, months=120):
    """Complete monthly returns of the last `months` months up to trade_close (columns: assets sorted).

    Uses only prices up to trade_close. A missing price in the window is an error. An asset listed later shortens the
    window for every asset, by at most a year."""
    trade_close = month_end(prices, trade_close)
    data = prices.loc[:trade_close, sorted(set(tickers))]
    first = (trade_close.to_period("M") - months + 1).start_time  # first day of the window's first month
    listed = data.apply(pd.Series.first_valid_index).max()  # the latest first close of any asset
    first = max(first, (listed.to_period("M") + 1).start_time)
    before = data.index[data.index < first]
    assert len(before), "window too short: no close before its first month"
    window = data.loc[before[-1]:]
    assert not window.isna().any().any(), "missing prices in the window"
    monthly = (1 + window.pct_change().iloc[1:]).resample("ME").prod() - 1
    assert months - 12 <= len(monthly) <= months, "window too short"
    return monthly


def monthly_estimates(prices, tickers, trade_close, months=120, scale=3):
    """(mu, Sigma) per stage: sample mean and covariance of monthly_returns times scale, no shrinkage."""
    monthly = monthly_returns(prices, tickers, trade_close, months)
    return monthly.mean().values * scale, monthly.cov().values * scale


def garch_variances(r2, vbar, alpha, beta):
    """GARCH(1,1) daily variances from squared demeaned returns r2, starting at vbar:
    s2_t = vbar*(1 - alpha - beta) + alpha*r2_{t-1} + beta*s2_{t-1}."""
    return np.r_[vbar, lfilter([1], [1, -beta], vbar * (1 - alpha - beta) + alpha * r2[:-1], zi=[beta * vbar])[0]]


def garch(r, params=None):
    """GARCH(1,1) of daily returns r by Gaussian quasi-maximum likelihood with variance targeting (vbar = mean(r^2)).

    Searched as persistence phi = alpha + beta <= 0.999 and share alpha/phi. params: a fixed (alpha, beta) instead of
    the fit. "next" is the variance of the day after the last return; "ok": converged, phi below its bound and
    alpha >= 1e-3."""
    r = r - r.mean()
    r2 = r ** 2
    vbar = r2.mean()

    def variances(alpha, beta):
        return garch_variances(r2, vbar, alpha, beta)

    ok = True
    if params is None:
        def nll(x):
            s = variances(x[1] * x[0], (1 - x[1]) * x[0])
            return 0.5 * (np.log(s) + r2 / s).sum()

        fit = minimize(nll, [0.97, 0.08], bounds=[(0, 0.999), (0, 1)], method="L-BFGS-B")
        params = fit.x[1] * fit.x[0], (1 - fit.x[1]) * fit.x[0]
        ok = bool(fit.success) and fit.x[0] < 0.999 - 1e-6 and params[0] >= 1e-3
    alpha, beta = params
    s = variances(alpha, beta)
    return {"alpha": alpha, "beta": beta, "vbar": vbar, "next": vbar * (1 - alpha - beta) + alpha * r2[-1] + beta * s[-1],
            "ok": ok}


def garch_stage_variances(fit, stages, days=21):
    """Expected variance of each of the next `stages` stages of `days` trading days from a garch() fit.

    Sums E s2_{t+k} = vbar + phi^(k-1)*(s2_{t+1} - vbar) over each stage's days, skipping day 1 (cutoff to trade)."""
    phi = fit["alpha"] + fit["beta"]
    k = np.arange(2, 2 + days * stages).reshape(stages, days)
    return (fit["vbar"] + phi ** (k - 1) * (fit["next"] - fit["vbar"])).sum(axis=1)
