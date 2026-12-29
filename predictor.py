"""Validate a customer and run the exported neural network with NumPy."""
import json
import math
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_ann.json"

GEOGRAPHIES = ["France", "Germany", "Spain"]
GENDERS = ["Female", "Male"]

# name: (minimum, maximum, whole numbers only)
NUMERIC_FIELDS = {
    "CreditScore": (300, 900, True),
    "Age": (18, 100, True),
    "Tenure": (0, 10, True),
    "Balance": (0, 10_000_000, False),
    "NumOfProducts": (1, 4, True),
    "HasCrCard": (0, 1, True),
    "IsActiveMember": (0, 1, True),
    "EstimatedSalary": (0, 10_000_000, False),
}

FEATURES = [
    "CreditScore", "Gender", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary",
    "Geography_France", "Geography_Germany", "Geography_Spain",
]


def encode(customer):
    """Turn a valid customer into the model's 12 numbers."""
    values = {name: float(customer[name]) for name in NUMERIC_FIELDS}
    values["Gender"] = float(GENDERS.index(customer["Gender"]))
    for country in GEOGRAPHIES:
        values[f"Geography_{country}"] = float(customer["Geography"] == country)
    return [values[name] for name in FEATURES]


def validate(customer):
    """Return a cleaned copy of the customer, or raise ValueError."""
    required = ["Geography", "Gender", *NUMERIC_FIELDS]
    missing = [name for name in required if customer.get(name) in (None, "")]
    if missing:
        raise ValueError("Missing required field(s): " + ", ".join(missing))

    clean = {}
    for name, options in (("Geography", GEOGRAPHIES), ("Gender", GENDERS)):
        clean[name] = str(customer[name]).strip()
        if clean[name] not in options:
            raise ValueError(f"{name} must be one of: {', '.join(options)}")

    for name, (low, high, whole) in NUMERIC_FIELDS.items():
        try:
            value = float(customer[name])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be a number.") from None
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be between {low:,} and {high:,}.")
        if whole and not value.is_integer():
            raise ValueError(f"{name} must be a whole number.")
        clean[name] = value
    return clean


class ChurnModel:
    def __init__(self, path=MODEL_PATH):
        saved = json.loads(Path(path).read_text())
        if saved["features"] != FEATURES:
            raise RuntimeError("The model file does not match the app's feature order.")
        self.mean = np.array(saved["mean"])
        self.scale = np.array(saved["scale"])
        self.threshold = saved["threshold"]
        self.test_roc_auc = saved["test_roc_auc"]
        self.layers = [
            (np.array(layer["weights"]), np.array(layer["bias"]), layer["activation"])
            for layer in saved["layers"]
        ]

    def probabilities(self, rows):
        out = (np.asarray(rows, dtype=float) - self.mean) / self.scale
        for weights, bias, activation in self.layers:
            out = out @ weights + bias
            out = np.maximum(out, 0) if activation == "relu" else 1 / (1 + np.exp(-out))
        return out.ravel()

    def predict(self, customer):
        probability = float(self.probabilities([encode(validate(customer))])[0])
        churn = probability >= self.threshold
        return {
            "churn": churn,
            "prediction": "Likely to leave" if churn else "Likely to stay",
            "churn_probability": round(probability, 4),
            "threshold": self.threshold,
        }
