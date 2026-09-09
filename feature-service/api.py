from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import httpx

app = FastAPI(title="Feature Engineering Service")

ML_SCORE_URL = "http://localhost:8001/score"


class RawTransaction(BaseModel):
    txn_id:     str
    amt:        float
    lat:        float
    long:       float
    merch_lat:  float
    merch_long: float
    city_pop:   float
    dob:        str
    unix_time:  int
    category:   str
    is_fraud:   Optional[int] = None   # ground truth label, testing only


class EnrichedDecision(BaseModel):
    txn_id:       str
    amt:          float
    risk_score:   float
    risk_label:   str
    decision:     str
    explanation:  dict
    ground_truth: Optional[int] = None


@app.post("/process", response_model=EnrichedDecision)
async def process_transaction(txn: RawTransaction):
    # Forward raw transaction fields directly to the scoring service.
    # Feature engineering (haversine, one-hot category, age, etc.) now
    # happens inside score_api via shared/feature_schema.py — single
    # source of truth, no duplication here.
    score_payload = txn.model_dump(exclude={'is_fraud'})

    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(ML_SCORE_URL, json=score_payload, timeout=5.0)
            resp.raise_for_status()
            score_result = resp.json()
        except httpx.RequestError:
            raise HTTPException(503, "ML scoring service unreachable")
        except httpx.HTTPStatusError as e:
            raise HTTPException(502, f"ML scoring service error: {e.response.text}")

    return EnrichedDecision(
        txn_id       = txn.txn_id,
        amt          = txn.amt,
        risk_score   = score_result['risk_score'],
        risk_label   = score_result['risk_label'],
        decision     = score_result['decision'],
        explanation  = score_result['explanation'],
        ground_truth = txn.is_fraud,
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "feature-engineering"}