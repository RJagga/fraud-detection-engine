import os
import uuid
import random
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_CSV = os.path.join(BASE_DIR, 'data', 'fraudTest.csv')

_df_cache = None


def _load_test_data() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        _df_cache = pd.read_csv(TEST_CSV)
    return _df_cache


def _row_to_transaction(row: pd.Series) -> dict:
    return {
        'txn_id':     str(uuid.uuid4()),
        'amt':        float(row['amt']),
        'lat':        float(row['lat']),
        'long':       float(row['long']),
        'merch_lat':  float(row['merch_lat']),
        'merch_long': float(row['merch_long']),
        'city_pop':   float(row['city_pop']),
        'dob':        str(row['dob']),
        'unix_time':  int(row['unix_time']),
        'category':   str(row['category']),
        'is_fraud':   int(row['is_fraud']),
    }


def generate_transaction_stream(n=500, fraud_rate=0.1) -> list:
    """
    Sample n real rows from fraudTest.csv (held-out data — the model never
    trained on this), replayed as a 'live stream'. fraud_rate controls the
    proportion of fraud rows sampled in, so you can stress-test detection
    at a higher rate than the dataset's natural ~0.4%.
    """
    df = _load_test_data()

    n_fraud = int(n * fraud_rate)
    n_legit = n - n_fraud

    fraud_pool = df[df['is_fraud'] == 1]
    legit_pool = df[df['is_fraud'] == 0]

    fraud_sample = fraud_pool.sample(n=min(n_fraud, len(fraud_pool)), random_state=None)
    legit_sample = legit_pool.sample(n=min(n_legit, len(legit_pool)), random_state=None)

    combined = pd.concat([fraud_sample, legit_sample]).sample(frac=1)  # shuffle order
    return [_row_to_transaction(row) for _, row in combined.iterrows()]