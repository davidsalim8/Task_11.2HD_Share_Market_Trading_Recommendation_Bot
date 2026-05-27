from pathlib import Path
import pandas as pd

from src.indicators import add_indicators


class DataAgent:
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)

    def stock_list(self):
        return pd.read_csv(self.data_dir / "fundamentals.csv")

    def get_data(self, stock_code):
        prices = pd.read_csv(self.data_dir / "stock_prices.csv")
        fundamentals = pd.read_csv(self.data_dir / "fundamentals.csv")

        prices = add_indicators(prices)
        prices = prices[prices["stock_code"] == stock_code].copy()
        fundamentals = fundamentals[fundamentals["stock_code"] == stock_code].iloc[0].to_dict()

        if prices.empty:
            raise ValueError(f"No price data found for {stock_code}")

        return {"prices": prices, "fundamentals": fundamentals, "latest": prices.iloc[-1].to_dict()}
