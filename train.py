# train.py
import os
import numpy as np
import pandas as pd
from preprocess import load_data, prepare_for_model
from model import build_cnn_lstm_autoencoder
from utils import save_scaler
from sklearn.model_selection import train_test_split

DATA_CSV = "data/synthetic_health.csv"
FEATURES = ["heart_rate","spo2","sys_bp","dia_bp","resp_rate"]
WINDOW = 32
MODEL_PATH = "results/model.h5"
SCALER_PATH = "results/scaler.pkl"

def main():
    os.makedirs("results", exist_ok=True)
    df = load_data(DATA_CSV)

    # For training autoencoder on *normal* data only: filter out rows labeled anomaly if available.
    if "is_anomaly" in df.columns:
        normal_df = df[df["is_anomaly"] == 0].reset_index(drop=True)
    else:
        normal_df = df.copy()

    windows, scaler = prepare_for_model(normal_df, FEATURES, window_size=WINDOW, step=1, scaler_path=SCALER_PATH)
    print("Windows shape:", windows.shape)
    # windows shape (n_windows, window, n_features)
    # Split for validation
    X_train, X_val = train_test_split(windows, test_size=0.15, random_state=42)

    model = build_cnn_lstm_autoencoder(WINDOW, len(FEATURES), latent_dim=64)
    model.summary()

    # Train
    history = model.fit(
        X_train, X_train,
        epochs=25,
        batch_size=64,
        validation_data=(X_val, X_val)
    )
    model.save(MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")
    # save training history if needed
    np.save("results/history_loss.npy", history.history['loss'])
    np.save("results/history_val_loss.npy", history.history['val_loss'])
    print("Training complete.")

if __name__ == "__main__":
    main()
