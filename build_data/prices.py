from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE = Path(__file__).resolve().parents[1] / "data" / "prices.parquet"
VOLUME_CACHE = CACHE.with_name("dollar_volume.parquet")
# fixed range so every run sees the same prices; the sector ETFs list on 1998-12-22
START, END = "1999-01-01", "2026-09-01"


def download(tickers):
    return yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)["Close"]


def extend_back(cached):
    """The cache with every column's history from START prepended, cached prices unchanged.

    Yahoo re-adjusts prices for later dividends, so the download is checked against the cache on shared dates and
    rescaled to the cache's first close.
    """
    new = download(list(cached.columns))[cached.columns]
    first, shared = cached.index[0], new.reindex(cached.index)
    assert (shared.isna() == cached.isna()).all().all(), "the download has other missing prices than the cache"
    diff = (shared.pct_change() - cached.pct_change()).abs().max()
    assert (diff.fillna(0) < 1e-5).all(), f"the download's returns differ from the cache: {diff[diff >= 1e-5]}"
    earlier = new[new.index < first] * (cached.loc[first] / new.loc[first])
    return pd.concat([earlier, cached])


def load_prices(tickers):
    """Adjusted daily closes for [START, END), downloaded once and cached in data/prices.parquet; columns sorted."""
    cached = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame()
    changed = len(cached) and cached.index[0] > pd.Timestamp(START) + pd.Timedelta(days=7)
    if changed:
        cached = extend_back(cached)
    missing = [t for t in tickers if t not in cached.columns]
    if missing:
        new = download(missing)
        assert set(missing) <= set(new.columns) and not new.isna().all().any(), f"download failed for {missing}"
        cached = pd.concat([cached, new], axis=1).sort_index()
    if changed or missing:
        cached.columns.name = None
        cached.to_parquet(CACHE)
    return cached[sorted(set(tickers))].dropna(how="all")


def download_volume(tickers):
    raw = yf.download(tickers, start=START, end=END, auto_adjust=False, progress=False)
    return raw["Close"] * raw["Volume"]


def load_dollar_volume(tickers):
    """Daily traded value in dollars (unadjusted close times volume) for [START, END), cached in
    data/dollar_volume.parquet. Used only to calibrate the impact costs."""
    cached = pd.read_parquet(VOLUME_CACHE) if VOLUME_CACHE.exists() else pd.DataFrame()
    changed = len(cached) and cached.index[0] > pd.Timestamp(START) + pd.Timedelta(days=7)
    if changed:
        new = download_volume(list(cached.columns))[cached.columns]
        cached = pd.concat([new[new.index < cached.index[0]], cached])
    missing = [t for t in tickers if t not in cached.columns]
    if missing:
        new = download_volume(missing)
        assert set(missing) <= set(new.columns) and not new.isna().all().any(), f"download failed for {missing}"
        cached = pd.concat([cached, new], axis=1).sort_index()
    if changed or missing:
        cached.columns.name = None
        cached.to_parquet(VOLUME_CACHE)
    return cached[sorted(set(tickers))]
