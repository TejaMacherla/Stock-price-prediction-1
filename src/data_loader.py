import yfinance as yf
import os

os.makedirs("data", exist_ok=True)

stocks = [
    "AAPL",
    "MSFT",
    "NVDA",
    "TSLA",
    "GOOGL"
]

for ticker in stocks:

    print(f"Downloading {ticker}...")

    df = yf.download(
        ticker,
        start="2020-01-01",
        end="2026-01-01",
        auto_adjust=True
    )

    df.to_csv(f"data/{ticker}.csv")

print("Done!")