"""
Publishes synthetic transactions onto the `transactions.raw` Kafka topic.
This is the Kafka-based counterpart to test_batch.py's direct HTTP calls —
same underlying data (generate_transaction_stream), different transport.

Usage:
    python kafka_producer.py --n 50 --fraud-rate 0.1
"""

import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from confluent_kafka import Producer
from synthetic_data import generate_transaction_stream

BOOTSTRAP_SERVERS = "localhost:9092"
TOPIC = "transactions.raw"


def delivery_report(err, msg):
    if err is not None:
        print(f"  ✘ Delivery failed for txn {msg.key().decode()}: {err}")
    # Successful deliveries are intentionally silent — with hundreds of
    # messages, printing every ack just drowns out the summary at the end.


def run_producer(n: int, fraud_rate: float):
    producer = Producer({"bootstrap.servers": BOOTSTRAP_SERVERS})
    txns = generate_transaction_stream(n=n, fraud_rate=fraud_rate)

    print(f"Publishing {len(txns)} transactions to '{TOPIC}'...")

    for txn in txns:
        producer.produce(
            TOPIC,
            key=txn["txn_id"].encode("utf-8"),
            value=json.dumps(txn).encode("utf-8"),
            callback=delivery_report,
        )
        # Non-blocking — lets the internal queue drain without stalling
        # the loop on every single message.
        producer.poll(0)

    print("Flushing remaining messages...")
    remaining = producer.flush(timeout=10)

    if remaining > 0:
        print(f"Warning: {remaining} messages were not delivered before timeout.")
    else:
        print(f"All {len(txns)} transactions published successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--fraud-rate", type=float, default=0.1)
    args = parser.parse_args()

    run_producer(n=args.n, fraud_rate=args.fraud_rate)