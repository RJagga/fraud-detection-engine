import os
import sys
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from explainer import explain_prediction

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'shared'))
from feature_schema import build_feature_row, FEATURE_COLUMNS, SCALE_COLUMNS

app = FastAPI(title="Fraud Detection Scoring API")

# Load artifacts once at startup
model     = joblib.load('artifacts/xgboost_model.pkl')
scaler    = joblib.load('artifacts/scaler.pkl')
config    = joblib.load('artifacts/config.pkl')
THRESHOLD = float(config['threshold'])

# Sanity check: fail fast at startup if config and shared schema ever disagree
EXPECTED_COLUMNS = config['feature_columns']
if EXPECTED_COLUMNS != FEATURE_COLUMNS:
    raise RuntimeError(
        "Schema mismatch: model was trained on different feature columns "
        "than shared/feature_schema.py currently defines. Retrain or fix schema."
    )

class TransactionRequest(BaseModel):
    txn_id:     str
    amt:        float
    lat:        float
    long:       float
    merch_lat:  float
    merch_long: float
    city_pop:   float
    dob:        str     # 'YYYY-MM-DD'
    unix_time:  int
    category:   str


class ScoreResponse(BaseModel):
    txn_id:      str
    risk_score:  float
    risk_label:  str
    decision:    str
    explanation: dict


@app.post("/score", response_model=ScoreResponse)
def score_transaction(txn: TransactionRequest):
    raw = txn.model_dump()
    features = build_feature_row(raw)  # dict, ordered per FEATURE_COLUMNS

    X = pd.DataFrame([features])[FEATURE_COLUMNS]
    X[SCALE_COLUMNS] = scaler.transform(X[SCALE_COLUMNS])

    risk_score = float(model.predict_proba(X)[0][1])

    if risk_score >= THRESHOLD:
        decision, risk_label = "BLOCK", "HIGH"
    elif risk_score >= THRESHOLD * 0.6:
        decision, risk_label = "FLAG", "MEDIUM"
    else:
        decision, risk_label = "APPROVE", "LOW"

    explanation = explain_prediction(features, FEATURE_COLUMNS)

    return ScoreResponse(
        txn_id=txn.txn_id,
        risk_score=round(risk_score, 4),
        risk_label=risk_label,
        decision=decision,
        explanation=explanation
    )


@app.get("/health")
def health():
    return {"status": "ok", "threshold": float(THRESHOLD)}