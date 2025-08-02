import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../data/AAPL_data.csv", index_col="Date", parse_dates=True)
df["Close"].plot(figsize=(10, 6), title="AAPL Closing Price")
plt.show()
