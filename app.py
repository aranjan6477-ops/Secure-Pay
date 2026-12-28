import os, io, sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "fraud_model.joblib")
DB_PATH = os.path.join(APP_DIR, "transactions.db")
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT, amount REAL, prediction TEXT, fraud_probability REAL
    )""")
    return conn

def build_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])

def train_demo_model():
    # Clearly synthetic demonstration data; replace with a real, anonymized dataset for valid results.
    X, y = make_classification(
        n_samples=6000, n_features=30, n_informative=12, n_redundant=8,
        n_repeated=0, n_classes=2, weights=[0.97, 0.03],
        class_sep=1.2, random_state=42
    )
    df = pd.DataFrame(X, columns=FEATURES)
    # Give Amount/Time plausible non-negative scales for the demo interface.
    df["Amount"] = np.abs(df["Amount"]) * 120
    df["Time"] = np.abs(df["Time"]) * 1000
    model = build_pipeline()
    model.fit(df[FEATURES], y)
    joblib.dump({"model": model, "features": FEATURES, "mode": "synthetic demo"}, MODEL_PATH)

def load_bundle():
    if not os.path.exists(MODEL_PATH):
        train_demo_model()
    return joblib.load(MODEL_PATH)

def metrics_for(model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred))*100, 2),
        "precision": round(float(precision_score(y_test, pred, zero_division=0))*100, 2),
        "recall": round(float(recall_score(y_test, pred, zero_division=0))*100, 2),
        "f1": round(float(f1_score(y_test, pred, zero_division=0))*100, 2),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0,1]).tolist()
    }

@app.route("/")
def index():
    bundle = load_bundle()
    return render_template("index.html", mode=bundle.get("mode", "trained model"))

@app.post("/api/predict")
def predict():
    try:
        payload = request.get_json(force=True)
        row = {name: float(payload.get(name, 0) or 0) for name in FEATURES}
        bundle = load_bundle()
        X = pd.DataFrame([row], columns=bundle["features"])
        model = bundle["model"]
        probability = float(model.predict_proba(X)[0][1])
        label = "FRAUDULENT" if probability >= 0.5 else "GENUINE"
        conn = get_db()
        conn.execute("INSERT INTO predictions(created_at,amount,prediction,fraud_probability) VALUES(?,?,?,?)",
                     (datetime.now().isoformat(timespec="seconds"), row["Amount"], label, probability))
        conn.commit()
        conn.close()
        return jsonify({"prediction": label, "probability": round(probability*100, 2),
                        "mode": bundle.get("mode", "trained model")})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.post("/api/train")
def train():
    if "dataset" not in request.files:
        return jsonify({"error": "Please select a CSV file."}), 400
    file = request.files["dataset"]
    try:
        df = pd.read_csv(file)
        required = FEATURES + ["Class"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            return jsonify({"error": "Missing required columns: " + ", ".join(missing)}), 400
        df = df[required].replace([np.inf, -np.inf], np.nan).dropna()
        df["Class"] = df["Class"].astype(int)
        if set(df["Class"].unique()) != {0, 1} or df["Class"].value_counts().min() < 2:
            return jsonify({"error": "CSV must contain both Class 0 and Class 1, with at least two rows in each class."}), 400
        X, y = df[FEATURES], df["Class"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = build_pipeline()
        model.fit(X_train, y_train)
        metrics = metrics_for(model, X_test, y_test)
        joblib.dump({"model": model, "features": FEATURES, "mode": "trained on uploaded CSV"}, MODEL_PATH)
        return jsonify({"message": "Model trained successfully on your CSV.", "metrics": metrics,
                        "rows_used": int(len(df)), "fraud_rows": int((y == 1).sum()),
                        "genuine_rows": int((y == 0).sum())})
    except Exception as exc:
        return jsonify({"error": "Could not train from this CSV: " + str(exc)}), 400

@app.post("/api/batch")
def batch():
    if "dataset" not in request.files:
        return jsonify({"error": "Please select a CSV file."}), 400
    try:
        df = pd.read_csv(request.files["dataset"])
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            return jsonify({"error": "Missing feature columns: " + ", ".join(missing)}), 400
        bundle = load_bundle()
        probabilities = bundle["model"].predict_proba(df[FEATURES])[..., 1]
        result = df.copy()
        result["Fraud_Probability_%"] = (probabilities * 100).round(2)
        result["Prediction"] = np.where(probabilities >= 0.5, "FRAUDULENT", "GENUINE")
        output = result.to_csv(index=False)
        return jsonify({"csv": output, "count": len(result),
                        "fraud_count": int((result["Prediction"] == "FRAUDULENT").sum())})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.get("/api/history")
def history():
    conn = get_db()
    rows = conn.execute("SELECT created_at, amount, prediction, fraud_probability FROM predictions ORDER BY id DESC LIMIT 8").fetchall()
    conn.close()
    return jsonify([{"time":r[0], "amount":r[1], "prediction":r[2], "probability":round(r[3]*100,2)} for r in rows])

if __name__ == "__main__":
    load_bundle()
    app.run(debug=True)
