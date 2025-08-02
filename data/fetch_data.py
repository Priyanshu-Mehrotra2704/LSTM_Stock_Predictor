import yfinance as yf

def fetch_stock_data(ticker="AAPL", start="2015-01-01", end="2024-12-31"):
    df = yf.download(ticker, start=start, end=end, progress=False)
    return df
