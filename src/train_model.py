from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from indicators import add_indicators

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "pe_ratio", "dividend_yield", "debt_ratio", "roe",
    "ma20", "ma50", "rsi14", "atr14",
]


def main():
    prices = pd.read_csv(DATA_DIR / "stock_prices.csv")
    fundamentals = pd.read_csv(DATA_DIR / "fundamentals.csv")

    data = add_indicators(prices).merge(fundamentals, on="stock_code", how="left")
    data = data.dropna(subset=FEATURES + ["future_return_20d", "label"])
    data.to_csv(DATA_DIR / "training_dataset.csv", index=False)

    x = data[FEATURES]
    y = data["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=120, random_state=42, class_weight="balanced")),
    ])
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    print(classification_report(y_test, preds))

    model_file = MODEL_DIR / "recommendation_model.pkl"
    joblib.dump({"model": model, "features": FEATURES}, model_file)
    print("Saved model to:", model_file)


if __name__ == "__main__":
    main()
