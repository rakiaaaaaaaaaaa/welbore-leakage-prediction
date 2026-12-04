"""Flask REST API: serves classical + deep model predictions, auto-generated
form schemas, XAI explanations, and dashboard summary stats to the Django
frontend.

Run:
    python app.py            # http://127.0.0.1:5001
"""

from __future__ import annotations

import io

import pandas as pd
from flask import Flask, jsonify, request, send_file, abort
from flask_cors import CORS

import config as cfg
import explain
import model_loader
import predict
import schema

app = Flask(__name__)
CORS(app)

TASKS = ("q1", "q2", "q3")
TASK_LABELS = {
    "q1": "Leakage occurrence (classification)",
    "q2": "Time-to-leak (regression)",
    "q3": "Leak severity / flow rate (regression)",
}


@app.get("/api/health")
def health():
    res = model_loader.get_resources()
    return jsonify({"status": "ok", "n_training_rows": res.n_rows, "deep_variant": cfg.DEEP_VARIANT})


# ---------------------------------------------------------------------------
# Form schema (auto-generated forms)
# ---------------------------------------------------------------------------
@app.get("/api/schema/classical/<task>")
def get_classical_schema(task):
    if task not in TASKS:
        abort(404)
    res = model_loader.get_resources()
    return jsonify(schema.classical_schema(task, res))


@app.get("/api/schema/deep")
def get_deep_schema():
    res = model_loader.get_resources()
    return jsonify(schema.deep_schema(res))


# ---------------------------------------------------------------------------
# Single-record prediction
# ---------------------------------------------------------------------------
@app.post("/api/predict/classical/<task>")
def predict_classical_route(task):
    if task not in TASKS:
        abort(404)
    res = model_loader.get_resources()
    body = request.get_json(force=True)
    field_specs = schema.classical_schema(task, res)["fields"]
    row = schema.expand_submission(body.get("values", body), field_specs)
    result = predict.predict_classical(task, row, res)
    return jsonify({"task": task, "model": "classical", **result})


@app.post("/api/predict/deep")
def predict_deep_route():
    res = model_loader.get_resources()
    body = request.get_json(force=True)
    field_specs = schema.deep_schema(res)["fields"]
    row = schema.expand_submission(body.get("values", body), field_specs)
    op_history = body.get("op_history", [])
    result = predict.predict_deep(row, op_history, res)
    return jsonify({"task": "all", "model": "deep", **result})


# ---------------------------------------------------------------------------
# Batch prediction (CSV upload, classical models -- see README for why deep
# batch isn't offered: operation-history sequences aren't a flat-CSV shape)
# ---------------------------------------------------------------------------
@app.post("/api/predict/batch/<task>")
def predict_batch_route(task):
    if task not in TASKS:
        abort(404)
    if "file" not in request.files:
        return jsonify({"error": "no file uploaded"}), 400
    res = model_loader.get_resources()
    df = pd.read_csv(request.files["file"])
    out = predict.predict_classical_batch(task, df, res)
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode("utf-8")), mimetype="text/csv",
        as_attachment=True, download_name=f"{task}_predictions.csv",
    )


# ---------------------------------------------------------------------------
# Explanations (step 6 XAI)
# ---------------------------------------------------------------------------
@app.get("/api/explain/<task>")
def get_explain(task):
    if task not in TASKS:
        abort(404)
    data = explain.importance_summary(task)
    data["figures"] = explain.list_figures(task)
    return jsonify(data)


@app.get("/api/explain/figure/<path:filename>")
def get_explain_figure(filename):
    path = explain.figure_path(filename)
    if path is None:
        abort(404)
    return send_file(path, mimetype="image/png")


# ---------------------------------------------------------------------------
# Dashboard summary
# ---------------------------------------------------------------------------
@app.get("/api/summary")
def get_summary():
    res = model_loader.get_resources()
    leaderboards = {}
    for task in TASKS:
        path = cfg.COMPARISON_DIR / "tables" / f"{task}_leaderboard.csv"
        leaderboards[task] = pd.read_csv(path).to_dict(orient="records") if path.exists() else []
    return jsonify({
        "n_training_rows": res.n_rows,
        "leak_rate": res.leak_rate,
        "task_labels": TASK_LABELS,
        "leaderboards": leaderboards,
        "deep_variant": cfg.DEEP_VARIANT,
    })


if __name__ == "__main__":
    model_loader.get_resources()  # warm up (load models) before serving
    app.run(host="127.0.0.1", port=5001, debug=False)
