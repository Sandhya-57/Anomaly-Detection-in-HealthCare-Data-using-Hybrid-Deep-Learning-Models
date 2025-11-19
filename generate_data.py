# generate_data.py
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

OUT_CSV = "synthetic_health.csv"

def generate_baseline(n=2000, seed=42):
    np.random.seed(seed)
    times = [datetime.now() + timedelta(seconds=i*60) for i in range(n)]
    # features: heart_rate, spo2, sys_bp, dia_bp, resp_rate
    hr = np.clip(np.random.normal(75, 5, n), 40, 180)
    spo2 = np.clip(np.random.normal(98, 1, n), 70, 100)
    sys_bp = np.clip(np.random.normal(120, 8, n), 60, 200)
    dia_bp = np.clip(np.random.normal(80, 6, n), 40, 140)
    resp = np.clip(np.random.normal(16, 2, n), 6, 40)
    df = pd.DataFrame({
        "timestamp": times,
        "heart_rate": hr,
        "spo2": spo2,
        "sys_bp": sys_bp,
        "dia_bp": dia_bp,
        "resp_rate": resp
    })
    return df

def inject_anomalies(df, n_anom=25, magnitude=3.5, seed=123):
    np.random.seed(seed)
    df = df.copy()
    idx = np.random.choice(df.index[50:-50], n_anom, replace=False)
    for i in idx:
        # choose a random feature to perturb
        col = np.random.choice(["heart_rate","spo2","sys_bp","dia_bp","resp_rate"])
        val = df.loc[i, col]
        if col == "spo2":
            df.loc[i, col] = np.clip(val - magnitude*5, 50, 100)
        else:
            df.loc[i, col] = val * (1 + (np.random.choice([-1,1]) * magnitude))
        # mark as anomaly
        df.loc[i, "is_anomaly"] = 1
    df["is_anomaly"] = df.get("is_anomaly", 0).fillna(0).astype(int)
    return df

def main():
    df = generate_baseline(3000)
    df = inject_anomalies(df, n_anom=40)
    os.makedirs("data", exist_ok=True)
    df.to_csv(os.path.join("data", OUT_CSV), index=False)
    print(f"Saved synthetic dataset to data/{OUT_CSV}. Rows: {len(df)}")

if __name__ == "__main__":
    main()
