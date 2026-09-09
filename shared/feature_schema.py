"""
Single source of truth for feature engineering.
Both train.py (ml-service) and api.py (feature-service) import this module.
Never duplicate this logic elsewhere.
"""

import math
from datetime import datetime

# Fixed, ordered list — locks one-hot column order for train + serving.
# If Sparkov ever shows a category not in this list, it gets bucketed as 'other'.
CATEGORIES = [
    'entertainment', 'food_dining', 'gas_transport', 'grocery_net',
    'grocery_pos', 'health_fitness', 'home', 'kids_pets',
    'misc_net', 'misc_pos', 'personal_care', 'shopping_net',
    'shopping_pos', 'travel'
]

# Final, ordered list of columns the model is trained on / expects at inference.
# Order matters — this IS the contract.
FEATURE_COLUMNS = (
    ['amt', 'distance_km', 'city_pop', 'age', 'hour', 'day_of_week', 'is_night']
    + [f'category_{c}' for c in CATEGORIES]
)

SCALE_COLUMNS = ['amt', 'distance_km', 'city_pop', 'age']

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) *
         math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_age(dob_str: str, ref_timestamp) -> float:
    """dob_str: 'YYYY-MM-DD'. ref_timestamp: unix epoch seconds."""
    dob = datetime.strptime(dob_str, '%Y-%m-%d')
    ref = datetime.fromtimestamp(ref_timestamp)
    age = ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))
    return float(age)


def encode_category(category: str) -> dict:
    """One-hot encode against the fixed CATEGORIES list. Unknown -> all zeros."""
    return {f'category_{c}': int(category == c) for c in CATEGORIES}


def raw_to_features(raw: dict) -> dict:
    """
    raw must contain:
        amt, lat, long, merch_lat, merch_long,
        city_pop, dob, unix_time, category
    Returns a flat dict with keys == FEATURE_COLUMNS (unordered dict is fine,
    ordering is enforced later via FEATURE_COLUMNS when building the DataFrame).
    """
    distance_km = haversine_km(
        raw['lat'], raw['long'],
        raw['merch_lat'], raw['merch_long']
    )

    dt = datetime.fromtimestamp(raw['unix_time'])
    hour = dt.hour
    day_of_week = dt.weekday()  # 0=Mon
    is_night = int(0 <= hour <= 5)

    age = compute_age(raw['dob'], raw['unix_time'])

    features = {
        'amt': float(raw['amt']),
        'distance_km': round(distance_km, 2),
        'city_pop': float(raw['city_pop']),
        'age': age,
        'hour': hour,
        'day_of_week': day_of_week,
        'is_night': is_night,
    }
    features.update(encode_category(raw['category']))
    return features


def build_feature_row(raw: dict) -> dict:
    """Returns features in exact FEATURE_COLUMNS order — use this everywhere."""
    features = raw_to_features(raw)
    return {col: features[col] for col in FEATURE_COLUMNS}