from pathlib import Path
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

TICKERS = ["CBA.AX", "BHP.AX", "CSL.AX", "WES.AX", "WOW.AX", "NAB.AX", "ANZ.AX", "MQG.AX", "TLS.AX", "RIO.AX"]

all_rows = []
for ticker in TICKERS:
    print(f"Downloading {ticker} from Yahoo Finance using yfinance...")
    df = yf.download(ticker, period="1y", interval="1d", auto_adjust=False, progress=False)
    
    if df.empty:
        print(f"No data returned for {ticker}")
        continue

    if isinstance(df.columns, pd.MultiIndex): 
        df.columns = [c[0] for c in df.columns]

    df = df.reset_index().rename(columns={
        "Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
    })
    
    df["stock_code"] = ticker
    all_rows.append(df[["stock_code", "date", "open", "high", "low", "close", "volume"]])

prices = pd.concat(all_rows, ignore_index=True)
prices["date"] = pd.to_datetime(prices["date"]).dt.date
prices.to_csv(DATA_DIR / "stock_prices.csv", index=False)

print(f"Saved real price data to {DATA_DIR / 'stock_prices.csv'}")
