import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error

def train_and_evaluate(model, X_train, y_train, X_test, y_test, scaler):
    model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)
    predicted = model.predict(X_test)
    predicted = scaler.inverse_transform(predicted)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    os.makedirs("results", exist_ok=True)
    plt.plot(actual, label="Actual")
    plt.plot(predicted, label="Predicted")
    plt.legend()
    plt.savefig("results/prediction_plot.png")
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    with open("results/metrics.txt", "w") as f:
        f.write(f"RMSE: {rmse}\nMAE: {mae}")
