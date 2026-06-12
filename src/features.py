import pandas as pd
import os

from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands

# Create output folder
os.makedirs("processed", exist_ok=True)


def create_features(df):

    # Moving Averages
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA50"] = df["Close"].rolling(50).mean()

    # Returns
    df["Returns"] = df["Close"].pct_change()

    # RSI
    df["RSI"] = RSIIndicator(
        close=df["Close"],
        window=14
    ).rsi()

    # MACD
    macd = MACD(df["Close"])

    df["MACD"] = macd.macd()
    df["MACD_SIGNAL"] = macd.macd_signal()

    # Bollinger Bands
    bb = BollingerBands(df["Close"])

    df["BB_HIGH"] = bb.bollinger_hband()
    df["BB_LOW"] = bb.bollinger_lband()

    # Volume Change
    df["Volume_Change"] = df["Volume"].pct_change()

    # Target
    df["Target"] = (
        df["Close"].shift(-1)
        > df["Close"]
    ).astype(int)

    df.dropna(inplace=True)

    return df


for file in os.listdir("data"):

    if not file.endswith(".csv"):
        continue

    filepath = os.path.join("data", file)

    print(f"Processing {file}")

    df = pd.read_csv(filepath)

    # Handle Yahoo Finance export
    if "Ticker" in str(df.iloc[0].values):
        df = df.iloc[1:]

    numeric_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = create_features(df)

    output_path = os.path.join(
        "processed",
        file
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved: {output_path} | Rows: {len(df)}"
    )

print("\nAll stocks processed successfully!")