# preprocess.py
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from utils import sliding_windows, save_scaler

def load_data(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    return df

def prepare_for_model(df, feature_cols, window_size=30, step=1, scaler_path="results/scaler.pkl"):
    # keep continuous features and drop timestamp/is_anomaly for modeling
    X = df[feature_cols].values.astype(float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    save_scaler(scaler, scaler_path)
    windows = sliding_windows(Xs, window_size, step=step)
    return windows, scaler

if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    df = load_data("data/synthetic_health.csv")
    feature_cols = ["heart_rate","spo2","sys_bp","dia_bp","resp_rate"]
    windows, scaler = prepare_for_model(df, feature_cols)
    print("Prepared windows shape:", windows.shape)
