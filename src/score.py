import json
import os
import joblib
import pandas as pd

model = None
features = None


def init():
    global model, features

    model_dir = os.getenv("AZUREML_MODEL_DIR")

    model_path = None
    for root, dirs, files in os.walk(model_dir):
        for file in files:
            if file.endswith(".pkl"):
                model_path = os.path.join(root, file)
                break

    if model_path is None:
        raise FileNotFoundError("No .pkl model file found.")

    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]


def run(raw_data):
    data = json.loads(raw_data)
    df = pd.DataFrame(data["data"])

    df = df[features]
    prediction = model.predict(df)

    return {
        "prediction": prediction.tolist()
    }