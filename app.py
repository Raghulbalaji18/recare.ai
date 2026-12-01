import os, json, io, uuid, tempfile
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from catboost import CatBoostClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "catboost_readmission_model.cbm")
METRICS_PATH = os.path.join(BASE_DIR, "benchmark_metrics.json")
SCHEMA_PATH = os.path.join(BASE_DIR, "input_schema.json")

app = Flask(__name__)
app.secret_key = "change-this-secret-key-for-production"

with open(METRICS_PATH, encoding="utf-8") as f:
    METRICS = json.load(f)
with open(SCHEMA_PATH, encoding="utf-8") as f:
    SCHEMA = json.load(f)

FEATURES = METRICS["feature_columns"]
CATEGORICAL = set(METRICS["categorical_columns"])
model = CatBoostClassifier()
model.load_model(MODEL_PATH)
DOWNLOADS = {}

def prepare_frame(frame):
    frame = frame.copy()
    # Ignore identifiers/target if a user includes them in an uploaded file.
    frame = frame.drop(columns=["encounter_id", "patient_nbr", "readmitted"], errors="ignore")
    missing = [c for c in FEATURES if c not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    frame = frame[FEATURES]
    for col in FEATURES:
        if col in CATEGORICAL:
            frame[col] = frame[col].fillna("Unknown").replace("?", "Unknown").astype(str)
        else:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame

def prediction_rows(frame):
    prepared = prepare_frame(frame)
    probabilities = model.predict_proba(prepared)[:, 1]
    labels = (probabilities >= 0.50).astype(int)
    results = frame.copy().reset_index(drop=True)
    results["readmission_probability"] = np.round(probabilities, 4)
    results["predicted_readmission"] = np.where(labels == 1, "Yes", "No")
    results["risk_band"] = pd.cut(
        probabilities, bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Lower model score", "Moderate model score", "Higher model score"]
    ).astype(str)
    return results, probabilities

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", metrics=METRICS, schema=SCHEMA)

@app.route("/predict-form", methods=["POST"])
def predict_form():
    row = {}
    for col, spec in SCHEMA.items():
        value = request.form.get(col, "").strip()
        if spec["type"] == "categorical":
            row[col] = value if value else "Unknown"
        else:
            row[col] = value if value else np.nan
    try:
        result, probs = prediction_rows(pd.DataFrame([row]))
        item = result.iloc[0].to_dict()
        return render_template("result.html", rows=[item], source="Single patient form")
    except Exception as exc:
        flash("Prediction error: " + str(exc), "error")
        return redirect(url_for("index"))

@app.route("/predict-csv", methods=["POST"])
def predict_csv():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename.lower().endswith(".csv"):
        flash("Please upload a valid .csv file.", "error")
        return redirect(url_for("index"))
    try:
        incoming = pd.read_csv(uploaded)
        results, probs = prediction_rows(incoming)
        csv_bytes = results.to_csv(index=False).encode("utf-8")
        token = uuid.uuid4().hex
        csv_path = os.path.join(tempfile.gettempdir(), "readmission_" + token + ".csv")
        with open(csv_path, "wb") as output_file:
            output_file.write(csv_bytes)
        DOWNLOADS[token] = csv_path
        preview = results.head(100).replace({np.nan: None}).to_dict(orient="records")
        return render_template(
            "result.html", rows=preview, source=uploaded.filename,
            total=len(results), download_url=url_for("download_results", token=token)
        )
    except Exception as exc:
        flash("Could not process CSV: " + str(exc), "error")
        return redirect(url_for("index"))

@app.route("/download-template")
def download_template():
    return send_file(os.path.join(BASE_DIR, "new_patient_template.csv"),
                     as_attachment=True, download_name="new_patient_template.csv")

@app.route("/download-results/<token>")
def download_results(token):
    path = DOWNLOADS.get(token)
    if not path or not os.path.isfile(path):
        flash("That download is no longer available. Please run the prediction again.", "error")
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True, download_name="readmission_predictions.csv")

@app.route("/health")
def health():
    return {"status": "ok", "model": "CatBoost", "features": len(FEATURES)}

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
