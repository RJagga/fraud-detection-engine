"""
Consumes raw transactions from `transactions.raw`, forwards each to the
ML scoring service (same call your FastAPI api.py makes), and publishes
the enriched result onto `transactions.scored`.

Requires ml-service's score_api to be running on localhost:8001
(uvicorn score_api:app --port 8001 --app-dir ml-service).

Usage:
    python kafka_consumer.py
"""

import sys
import os
import json
import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import httpx
from confluent_kafka import Consumer, Producer, KafkaError

BOOTSTRAP_SERVERS = "localhost:9092"
RAW_TOPIC = "transactions.raw"
SCORED_TOPIC = "transactions.scored"
ML_SCORE_URL = "http://localhost:8001/score"

running = True


def _handle_shutdown(signum, frame):
    global running
    print("\nShutdown signal received, finishing current message then exiting...")
    running = False


def score_transaction(txn: dict, http_client: httpx.Client) -> dict:
    """Forward to score_api, same payload shape as api.py's /process route."""
    score_payload = {k: v for k, v in txn.items() if k != "is_fraud"}
    resp = http_client.post(ML_SCORE_URL, json=score_payload, timeout=5.0)
    resp.raise_for_status()
    result = resp.json()

    return {
        "txn_id": txn["txn_id"],
        "amt": txn["amt"],
        "risk_score": result["risk_score"],
        "risk_label": result["risk_label"],
        "decision": result["decision"],
        "explanation": result["explanation"],
        "ground_truth": txn.get("is_fraud"),
    }


def delivery_report(err, msg):
    if err is not None:
        print(f"  ✘ Failed to publish scored result for {msg.key().decode()}: {err}")


def main():
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    consumer = Consumer({
        "bootstrap.servers": BOOTSTRAP_SERVERS,
        "group.id": "feature-service-group",
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,  # commit manually, only after a successful publish
    })
    producer = Producer({"bootstrap.servers": BOOTSTRAP_SERVERS})

    consumer.subscribe([RAW_TOPIC])
    print(f"Listening on '{RAW_TOPIC}'... (Ctrl+C to stop)")

    processed = 0
    caught = 0
    false_positives = 0

    with httpx.Client() as http_client:
        while running:
            msg = consumer.poll(timeout=1.0)

            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                print(f"Consumer error: {msg.error()}")
                continue

            try:
                txn = json.loads(msg.value().decode("utf-8"))
                result = score_transaction(txn, http_client)

                producer.produce(
                    SCORED_TOPIC,
                    key=result["txn_id"].encode("utf-8"),
                    value=json.dumps(result).encode("utf-8"),
                    callback=delivery_report,
                )
                producer.flush(timeout=5)  # ensure it's published before we commit

                consumer.commit(msg)  # only advance the offset on full success
                processed += 1

                label = "🚨 FRAUD" if result["ground_truth"] == 1 else "✅ LEGIT"
                flagged = "⚠️  FLAGGED" if result["decision"] != "APPROVE" else "   passed"
                if result["decision"] != "APPROVE" and result["ground_truth"] == 1:
                    caught += 1
                if result["decision"] != "APPROVE" and result["ground_truth"] == 0:
                    false_positives += 1

                print(f"{flagged} | {label} | score={result['risk_score']:.3f} | "
                      f"decision={result['decision']:<7} | ₹{result['amt']:,.0f}")

            except httpx.RequestError as e:
                print(f"  ✘ ML service unreachable, skipping commit (will retry on restart): {e}")
            except Exception as e:
                print(f"  ✘ Error processing message, skipping commit: {e}")

    print(f"\n--- Session summary ---")
    print(f"Processed: {processed} | Fraud caught: {caught} | False positives: {false_positives}")

    consumer.close()


if __name__ == "__main__":
    main()