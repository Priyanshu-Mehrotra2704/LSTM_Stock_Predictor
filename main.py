import pandas as pd
from data.fetch_data import fetch_stock_data
from src.preprocess import preprocess_close_prices
from src.model import build_model
from src.train import train_and_evaluate

df = fetch_stock_data("AAPL")

prices = df["Close"].dropna().astype(float).values
X, y, scaler = preprocess_close_prices(prices, seq_len=60)

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = build_model((X_train.shape[1], 1))
train_and_evaluate(model, X_train, y_train, X_test, y_test, scaler)
