# utils.py
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

def save_scaler(scaler, path):
    joblib.dump(scaler, path)

def load_scaler(path):
    return joblib.load(path)

def sliding_windows(data, window_size, step=1):
    """
    data: ndarray shape (n_samples, n_features)
    returns: ndarray shape (n_windows, window_size, n_features)
    """
    n = data.shape[0]
    windows = []
    for start in range(0, n - window_size + 1, step):
        windows.append(data[start:start+window_size])
    return np.array(windows)
