import pandas as pd
import joblib

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/features.csv")

features = [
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

X = df[features]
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

acc = accuracy_score(y_test, preds)

print(f"Accuracy: {acc:.4f}")

joblib.dump(
    model,
    "models/stock_model.pkl"
)

print("Model saved!")