from pathlib import Path
import json
import tempfile

import joblib
import pandas as pd

USE_AZURE_ML_ENDPOINT = True

AZURE_ML_SUBSCRIPTION_ID = "PASTE_SUBSCRIPTION_ID_HERE"
AZURE_ML_RESOURCE_GROUP = "deakinuni"
AZURE_ML_WORKSPACE = "Share-Market-Trading-Agent"
AZURE_ML_ENDPOINT_NAME = "share-trading-endpoint"


class MLAgent:
    def __init__(self, model_path="models/recommendation_model.pkl"):
        self.model_path = Path(model_path)
        self.bundle = None

    def predict(self, stock_data):
        row = self.make_feature_row(stock_data)

        if USE_AZURE_ML_ENDPOINT:
            prediction = self.predict_with_azure_ml(row)
            if prediction:
                return {"prediction": prediction, "source": "Azure ML online endpoint"}

        return self.predict_with_local_model(row)

    def make_feature_row(self, stock_data):
        f = stock_data["fundamentals"]
        l = stock_data["latest"]
        
        return pd.DataFrame([{
            "pe_ratio": f["pe_ratio"],
            "dividend_yield": f["dividend_yield"],
            "debt_ratio": f["debt_ratio"],
            "roe": f["roe"],
            "ma20": l["ma20"],
            "ma50": l["ma50"],
            "rsi14": l["rsi14"],
            "atr14": l["atr14"],
        }])

    def predict_with_azure_ml(self, row):
        try:
            from azure.ai.ml import MLClient
            from azure.identity import InteractiveBrowserCredential

            ml_client = MLClient(
                InteractiveBrowserCredential(),
                AZURE_ML_SUBSCRIPTION_ID,
                AZURE_ML_RESOURCE_GROUP,
                AZURE_ML_WORKSPACE,
            )

            payload = {"data": row.to_dict(orient="records")}
            
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
                json.dump(payload, f)
                request_file = f.name

            result = ml_client.online_endpoints.invoke(
                endpoint_name=AZURE_ML_ENDPOINT_NAME,
                request_file=request_file,
            )
            
            result = json.loads(result) if isinstance(result, str) else result
            prediction = result.get("prediction", "")
            if isinstance(prediction, list):
                prediction = prediction[0]
            return prediction

        
        except Exception as e:
            print(f"Azure ML endpoint was not used: {e}")
            return ""

    def predict_with_local_model(self, row):
            if self.bundle is None:
                if not self.model_path.exists():
                    return {
                        "prediction": "Hold",
                        "source": "fallback rule"
                    }

                self.bundle = joblib.load(self.model_path)

            features = self.bundle["features"]
            prediction = self.bundle["model"].predict(row[features])[0]

            return {
                "prediction": prediction,
                "source": "local trained model"
            }