"""
One-off provisioning script for Kafka topics.
Run this once after `docker compose up -d kafka` and before starting
the producer/consumer. Safe to re-run — creation of an existing topic
is a no-op (logs a warning, doesn't fail the script).

Usage:
    pip install confluent-kafka
    python infra/create_topics.py
"""

from confluent_kafka.admin import AdminClient, NewTopic

BOOTSTRAP_SERVERS = "localhost:9092"   # host machine -> use the PLAINTEXT_HOST listener

TOPICS = [
    NewTopic("transactions.raw", num_partitions=3, replication_factor=1),
    NewTopic("transactions.scored", num_partitions=3, replication_factor=1),
]


def main():
    admin = AdminClient({"bootstrap.servers": BOOTSTRAP_SERVERS})

    existing = admin.list_topics(timeout=10).topics.keys()
    to_create = [t for t in TOPICS if t.topic not in existing]

    if not to_create:
        print("All topics already exist:")
        for t in TOPICS:
            print(f"  - {t.topic}")
        return

    futures = admin.create_topics(to_create)

    for topic, future in futures.items():
        try:
            future.result()  # raises on failure
            print(f"Created topic: {topic}")
        except Exception as e:
            print(f"Failed to create topic {topic}: {e}")

    print("\nFinal topic list:")
    for t in TOPICS:
        print(f"  - {t.topic} (partitions={t.num_partitions})")


if __name__ == "__main__":
    main()