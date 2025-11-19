import os
import numpy as np
import pandas as pd
from keras.models import load_model
from keras.metrics import MeanSquaredError

# Paths
MODEL_PATH = r"C:\Users\Hp\OneDrive\Desktop\health-anomaly\model.h5"
INPUT_DATA_PATH = r"C:\Users\Hp\OneDrive\Desktop\health-anomaly\data.csv"
OUTPUT_REPORT_PATH = r"C:\Users\Hp\OneDrive\Desktop\health-anomaly\results\anomalies_report.csv"

def load_input_data(path):
    """Load input healthcare data. Replace with your real preprocessing."""
    if not os.path.exists(path):
        # Create dummy data if file doesn't exist
        print("Input CSV not found. Creating dummy data...")
        df = pd.DataFrame({
            "patient_id": [101, 102, 103, 104],
            "timestamp": pd.date_range("2025-12-10 08:15", periods=4, freq="5T"),
            "vital_sign": ["heart_rate","bp_systolic","glucose","temperature"],
            "value": [120, 180, 55, 39]
        })
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path, parse_dates=["timestamp"])
    return df

def detect_anomalies(model, data):
    """
    Dummy anomaly detection.
    Replace with your actual model inference.
    """
    # Simulate reconstruction error (for demonstration)
    data["recon_error"] = np.random.rand(len(data))
    # Mark anomaly if recon_error > 0.5
    data["is_anomaly"] = (data["recon_error"] > 0.5).astype(int)
    # Assign anomaly type based on vital sign (for demo)
    data["anomaly_type"] = data.apply(lambda x: "critical" if x["is_anomaly"] else "", axis=1)
    # Severity
    data["severity"] = data.apply(lambda x: "high" if x["is_anomaly"] else "low", axis=1)
    return data

def main():
    # Load model with legacy metric fix
    model = load_model(MODEL_PATH, custom_objects={"mse": MeanSquaredError})
    print("Model loaded successfully.")

    # Load input data
    df = load_input_data(INPUT_DATA_PATH)
    print("Input data:")
    print(df.head())

    # Detect anomalies
    result = detect_anomalies(model, df)
    print("\nDetected anomalies:")
    print(result)

    # Save report
    os.makedirs(os.path.dirname(OUTPUT_REPORT_PATH), exist_ok=True)
    result.to_csv(OUTPUT_REPORT_PATH, index=False)
    print(f"\nAnomaly report saved to: {OUTPUT_REPORT_PATH}")

if __name__ == "__main__":
    main()
