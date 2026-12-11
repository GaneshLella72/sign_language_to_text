"""Step 2 - Train a classifier on the collected landmarks."""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

CSV_PATH = os.path.join("data", "landmarks.csv")
MODEL_PATH = os.path.join("model", "sign_model.pkl")


def main():
    if not os.path.exists(CSV_PATH):
        raise SystemExit("No data found. Run collect_data.py first.")
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} samples, {df['label'].nunique()} classes")
    print(df["label"].value_counts().sort_index().to_string())

    X, y = df.drop(columns=["label"]).values, df["label"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    print(f"\nTest accuracy: {accuracy_score(y_te, pred) * 100:.2f}%\n")
    print(classification_report(y_te, pred))

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
