import numpy as np
import pandas as pd

def add_indicators(prices):
    """Add simple technical indicators used by the bot."""
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["stock_code", "date"])

    all_data = []

    for stock_code, data in prices.groupby("stock_code"):
        data = data.sort_values("date").copy()

        # Moving averages
        data["ma20"] = data["close"].rolling(20, min_periods=1).mean()
        data["ma50"] = data["close"].rolling(50, min_periods=1).mean()

        # RSI 14
        price_change = data["close"].diff()
        gain = price_change.clip(lower=0)
        loss = -price_change.clip(upper=0)

        avg_gain = gain.rolling(14, min_periods=1).mean()
        avg_loss = loss.rolling(14, min_periods=1).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        data["rsi14"] = 100 - (100 / (1 + rs))
        data["rsi14"] = data["rsi14"].fillna(50)

        # ATR 14
        previous_close = data["close"].shift(1)

        true_range = pd.concat([
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs()
        ], axis=1).max(axis=1)

        data["atr14"] = true_range.rolling(14, min_periods=1).mean()

        # Future return and label for model training only
        data["future_return_20d"] = data["close"].shift(-20) / data["close"] - 1

        data["label"] = np.select(
            [
                data["future_return_20d"] > 0.05,
                data["future_return_20d"] < -0.05,
                data["future_return_20d"].between(-0.05, 0.05)
            ],
            [
                "Buy",
                "Sell",
                "Hold"
            ],
            default=None
        )

        all_data.append(data)

    return pd.concat(all_data, ignore_index=True)
