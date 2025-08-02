import numpy as np
from sklearn.preprocessing import MinMaxScaler

def preprocess_close_prices(series, seq_len=90):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1, 1))
    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i-seq_len:i])
        y.append(scaled[i])
    return np.array(X), np.array(y), scaler
