# model.py (Updated for Windows 11 & correct dimensions)

from tensorflow import keras 
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPool1D, UpSampling1D
from tensorflow.keras.layers import LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model
from tensorflow.keras.metrics import MeanSquaredError
from keras.models import load_model
from keras.metrics import MeanSquaredError

def build_cnn_lstm_autoencoder(window_size, n_features, latent_dim=64):
    """
    CNN-LSTM Autoencoder with proper sequence reconstruction
    Supports window_size = 32 (or divisible by 4)
    """

    # Encoder
    inp = Input(shape=(window_size, n_features))
    x = Conv1D(32, kernel_size=3, padding='same', activation='relu')(inp)
    x = MaxPool1D(2)(x)          # 32 -> 16
    x = Conv1D(64, kernel_size=3, padding='same', activation='relu')(x)
    x = MaxPool1D(2)(x)          # 16 -> 8

    # LSTM Bottleneck
    x = LSTM(latent_dim, activation='tanh', return_sequences=False)(x)
    encoded = RepeatVector(window_size // 4)(x)  # 8 steps

    # Decoder
    x = LSTM(latent_dim, activation='tanh', return_sequences=True)(encoded)
    x = UpSampling1D(2)(x)       # 8 -> 16
    x = UpSampling1D(2)(x)       # 16 -> 32
    out = TimeDistributed(Dense(n_features))(x)  # Reconstruct original features

    model = Model(inp, out)
    model.compile(optimizer=Adam(1e-3), loss='mse')
    model.compile(optimizer='adam', loss='mse', metrics=[keras.metrics.mse])
    model = keras.models.Sequential([...])
    model.compile(optimizer='adam', loss='mse', metrics=[keras.metrics.MeanSquaredError()])
    model.compile(optimizer='adam', loss='mse', metrics=['mse'])
    model = load_model("model.h5")
    model = load_model("model.h5", custom_objects={'mse': MeanSquaredError()})
    MODEL_PATH = r"C:\Users\Hp\OneDrive\Desktop\health-anomaly\model.h5"
    model = load_model(MODEL_PATH, custom_objects={"mse": MeanSquaredError})
    model.save("model_saved", save_format="tf")
    model = load_model("model_saved")
    return model
