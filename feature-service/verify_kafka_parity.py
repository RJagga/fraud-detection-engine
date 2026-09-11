"""
Verifies the Kafka pipeline (producer -> kafka_consumer.py -> transactions.scored)
produces identical risk_score/decision output to the existing direct HTTP path
(api.py's /process -> score_api).

Requires running, in separate terminals, BEFORE you run this script:
    1. ml-service:      uvicorn score_api:app --port 8001
    2. feature-service:  uvicorn api:app --port 8002
    3. feature-service:  python kafka_consumer.py   (must already be running/listening)

Usage:
    python verify_kafka_parity.py --n 10
"""

import sys
import os
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import httpx
from confluent_kafka import Producer, Consumer
from synthetic_data import generate_transaction_stream

BOOTSTRAP_SERVERS = "localhost:9092"
RAW_TOPIC = "transactions.raw"
SCORED_TOPIC = "transactions.scored"
FEATURE_SERVICE_URL = "http://localhost:8002/process"


def run_http_baseline(txns: list) -> dict:
    results = {}
    with httpx.Client() as client:
        for txn in txns:
            resp = client.post(FEATURE_SERVICE_URL, json=txn, timeout=10)
            resp.raise_for_status()
            r = resp.json()
            results[r["txn_id"]] = {"risk_score": r["risk_score"], "decision": r["decision"]}
    return results


def publish_to_kafka(txns: list):
    producer = Producer({"bootstrap.servers": BOOTSTRAP_SERVERS})
    for txn in txns:
        producer.produce(
            RAW_TOPIC,
            key=txn["txn_id"].encode("utf-8"),
            value=json.dumps(txn).encode("utf-8"),
        )
    producer.flush(timeout=10)


def collect_kafka_results(txn_ids: list, timeout_seconds: int = 30) -> dict:
    # Fresh, unique consumer group so this always reads transactions.scored
    # from the beginning — independent of the long-running consumer's offsets.
    consumer = Consumer({
        "bootstrap.servers": BOOTSTRAP_SERVERS,
        "group.id": f"parity-check-{int(time.time())}",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })
    consumer.subscribe([SCORED_TOPIC])

    wanted = set(txn_ids)
    results = {}
    deadline = time.time() + timeout_seconds

    while wanted and time.time() < deadline:
        msg = consumer.poll(timeout=1.0)
        if msg is None or msg.error():
            continue
        r = json.loads(msg.value().decode("utf-8"))
        if r["txn_id"] in wanted:
            results[r["txn_id"]] = {"risk_score": r["risk_score"], "decision": r["decision"]}
            wanted.discard(r["txn_id"])

    consumer.close()
    return results


def main(n: int):
    txns = generate_transaction_stream(n=n, fraud_rate=0.2)
    txn_ids = [t["txn_id"] for t in txns]

    print(f"Generated {n} transactions. Scoring via direct HTTP path...")
    http_results = run_http_baseline(txns)

    print("Publishing the SAME transactions to Kafka (kafka_consumer.py must be running)...")
    publish_to_kafka(txns)

    print("Waiting for the Kafka pipeline to produce scored results...")
    kafka_results = collect_kafka_results(txn_ids)

    print(f"\n--- Parity check ({n} transactions) ---")
    mismatches = 0
    for txn_id in txn_ids:
        h = http_results.get(txn_id)
        k = kafka_results.get(txn_id)

        if k is None:
            print(f"✘ {txn_id[:8]}: no Kafka result received (timed out — is the consumer running?)")
            mismatches += 1
            continue

        if abs(h["risk_score"] - k["risk_score"]) > 1e-6 or h["decision"] != k["decision"]:
            print(f"✘ {txn_id[:8]}: HTTP={h} vs Kafka={k}")
            mismatches += 1

    if mismatches == 0:
        print(f"✅ All {n} transactions match exactly between the HTTP and Kafka paths.")
    else:
        print(f"⚠️  {mismatches} / {n} mismatches found — investigate before moving on.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    main(n=args.n)