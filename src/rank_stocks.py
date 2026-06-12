import pandas as pd
import joblib
import os

FEATURES = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "MA10",
    "MA20",
    "MA50",
    "Returns",
    "RSI",
    "MACD",
    "MACD_SIGNAL",
    "BB_HIGH",
    "BB_LOW",
    "Volume_Change"
]

results = []

valid_stocks = [
    "aapl.csv",
    "GOOGL.csv",
    "MSFT.csv",
    "NVDA.csv",
    "TSLA.csv"
]

for file in valid_stocks:
    if not file.endswith(".csv"):
        continue

    stock = file.replace(".csv", "")

    model = joblib.load(
        f"models/{stock}_model.pkl"
    )

    df = pd.read_csv(
        f"processed/{file}"
    )

    latest = df.tail(1)

    probability = model.predict_proba(
        latest[FEATURES]
    )[0][1]

    results.append({
        "Stock": stock,
        "Bullish_Probability": probability
    })

ranking = pd.DataFrame(results)

ranking = ranking.sort_values(
    by="Bullish_Probability",
    ascending=False
)

print("\nTop Stocks Today\n")
print(ranking)

ranking.to_csv(
    "models/stock_ranking.csv",
    index=False
)