import pandas as pd
import joblib
import os

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

os.makedirs("models", exist_ok=True)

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

    stock_name = file.replace(".csv", "")

    print(f"\nTraining {stock_name}")

    df = pd.read_csv(
        os.path.join("processed", file)
    )

    X = df[FEATURES]
    y = df["Target"]

    split = int(len(df) * 0.8)

    X_train = X[:split]
    X_test = X[split:]

    y_train = y[:split]
    y_test = y[split:]

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(
        y_test,
        preds
    )

    print(
        f"Accuracy: {acc:.4f}"
    )

    joblib.dump(
        model,
        f"models/{stock_name}_model.pkl"
    )

    results.append({
        "Stock": stock_name,
        "Accuracy": acc
    })

print("\n===== RESULTS =====")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print(results_df)

results_df.to_csv(
    "models/model_results.csv",
    index=False
)