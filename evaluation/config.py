import os

POOLS = {
    "sectors": ["XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB"],
    "multi_asset": ["SPY", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ", "DBC"],
}
# Stock pool: the first STOCKS_PER_SECTOR names of every ranked sector list, named after its size (stocks_50)
SECTOR_STOCKS = {
    "Information technology": "AAPL MSFT NVDA ORCL CSCO INTC IBM ADBE TXN QCOM",
    "Financials": "JPM BAC WFC GS MS C AXP BLK USB PNC",
    "Health care": "JNJ UNH PFE MRK LLY ABT AMGN TMO MDT BMY",
    "Energy": "XOM CVX COP SLB EOG OXY VLO HAL WMB DVN",
    "Consumer staples": "WMT COST PG KO PEP PM MO CL KMB GIS",
    "Consumer discretionary": "AMZN HD MCD NKE SBUX LOW TGT TJX F BKNG",
    "Industrials": "CAT BA HON UNP UPS GE MMM LMT DE FDX",
    "Utilities": "NEE DUK SO D AEP EXC XEL SRE ED PEG",
    "Materials": "APD SHW ECL NEM FCX NUE PPG IP VMC MLM",
    "Communication services": "GOOGL DIS CMCSA VZ T NFLX TMUS OMC TTWO LYV",
}
STOCKS_PER_SECTOR = 5
POOLS[f"stocks_{len(SECTOR_STOCKS) * STOCKS_PER_SECTOR}"] = [t for names in SECTOR_STOCKS.values()
                                                             for t in names.split()[:STOCKS_PER_SECTOR]]
# ETF pools at ten assets: sectors with real estate (IYR), multi_asset with inflation-linked Treasuries (TIP)
POOLS["sectors_10"] = POOLS["sectors"] + ["IYR"]
POOLS["multi_asset_10"] = POOLS["multi_asset"] + ["TIP"]

# Monthly decisions
MONTHS_PER_STAGE = 1
STAGE_FREQ = f"{MONTHS_PER_STAGE}MS"
T = 3
LAMBDA, C = 2, 0.001                 # classic Markowitz's risk aversion (every model uses 2); default proportional cost
RF_TICKER = "^IRX"                   # 13-week T-bill, in percent per year
RISK_FREE = "T-bill"                 # name of the risk-free asset in every pool (backtest.pool_prices)
LOOKAHEAD = T                        # extra stages after the last decision (backtest.bounds)
MAX_SHARE = float(os.environ.get("MAX_SHARE", 0.5))  # position cap after every trade; the comparison sets 0.2
# The last close a process may read: pool_prices cuts every pool there and the stage of the last decision ends at it
PRICE_END = os.environ.get("PRICE_END")
ESTIMATION_MONTHS = int(os.environ.get("ESTIMATION_MONTHS", 120))  # months of the estimation window
DAYS_PER_MONTH = 21                  # trading days in a monthly stage (the T-bill's yield, GARCH stage variances)
# Quadratic impact costs for a fund of FUND_SIZE dollars: trading IMPACT_SHARE of an asset's average daily dollar volume
# over the last IMPACT_DAYS days costs IMPACT_COST of the amount at average volatility, scaled by volatility
# (Engle, Ferstenberg & Russell 2012, as calibrated in Garleanu & Pedersen 2013)
FUND_SIZE = float(os.environ.get("FUND_SIZE", 0))
IMPACT_SHARE, IMPACT_COST, IMPACT_DAYS = 0.0159, 0.001, 63
# A fund that stays at FUND_SIZE (profits paid out): the impact coefficients do not grow with its wealth
FUND_CONSTANT = bool(int(os.environ.get("FUND_CONSTANT", 0)))
# Warm-up: each run starts 3 * WARMUP_QUARTERS months earlier from cash and is measured from its start, rebased to 1
WARMUP_QUARTERS = int(os.environ.get("WARMUP_QUARTERS", 0))
