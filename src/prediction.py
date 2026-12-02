
import os
import joblib
import pandas as pd

# Find project directory
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Trained model location
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "battery_rul_model.joblib"
)


def load_prediction_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run train_model.py first."
        )

    model_bundle = joblib.load(MODEL_PATH)

    return model_bundle


def predict_rul(
    discharge_cycle,
    capacity_Ah,
    avg_voltage,
    avg_current,
    avg_temperature,
    SOH
):

    # Load trained model
    model_bundle = load_prediction_model()

    model = model_bundle["model"]
    features = model_bundle["features"]

    # Prepare input data
    input_data = pd.DataFrame([{
        "discharge_cycle": discharge_cycle,
        "capacity_Ah": capacity_Ah,
        "avg_voltage": avg_voltage,
        "avg_current": avg_current,
        "avg_temperature": avg_temperature,
        "SOH": SOH
    }])

    # Maintain the training feature order
    input_data = input_data[features]

    # Predict remaining useful life
    prediction = model.predict(input_data)[0]

    # RUL cannot be negative
    prediction = max(0, prediction)

    return round(float(prediction), 2)
