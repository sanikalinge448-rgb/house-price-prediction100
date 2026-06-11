# ============================================================
# INFERENCE SCRIPT – House Price Prediction
# Use this to predict price for a single new house
# ============================================================

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load the saved model
model = joblib.load("house_price_model.pkl")
print("✅ Model loaded!")

# ── Example: predict for a new house ──────────────────────
# You must pass all the same features used during training.
# Below is a minimal example using default/average values.
# In production, replace these with real input values.

def predict_price(feature_dict: dict) -> float:
    """
    Takes a dict of house features and returns predicted sale price.
    """
    df = pd.DataFrame([feature_dict])
    log_pred = model.predict(df)
    price = np.expm1(log_pred)[0]
    return price


# ── Sample house (fill in real values) ───────────────────
sample_house = {
    # *** Replace with actual feature values from your dataset ***
    # This is just a demonstration placeholder
    "OverallQual"   : 7,
    "GrLivArea"     : 1800,
    "GarageCars"    : 2,
    "TotalBsmtSF"   : 900,
    "1stFlrSF"      : 1100,
    "FullBath"      : 2,
    "TotRmsAbvGrd"  : 7,
    "YearBuilt"     : 2003,
    "YearRemodAdd"  : 2003,
    "GarageArea"    : 500,
    # ... add ALL features used during training
}

print("\n📋 Sample Input:")
for k, v in sample_house.items():
    print(f"   {k}: {v}")

# NOTE: For a real prediction, pass a complete feature-engineered row
# from your preprocessing pipeline, not just raw values.
print("\n⚠️  NOTE: For full inference, pipe raw input through the")
print("   same preprocessing steps in house_price_prediction.py")
print("   then call model.predict() on the processed array.\n")
print("✅ Inference script ready for integration.")
