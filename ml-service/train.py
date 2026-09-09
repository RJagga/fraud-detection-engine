import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')

sys.path.insert(0, os.path.join(BASE_DIR, 'shared'))
from feature_schema import build_feature_row, FEATURE_COLUMNS, SCALE_COLUMNS  # noqa: E402

def load_and_engineer(path: str) -> tuple[pd.DataFrame, pd.Series]:
    print(f"Reading dataset from: {path}")
    df = pd.read_csv(path)

    print("Engineering features (this loops row-wise — a few minutes on 1.3M rows)...")
    rows = df.apply(lambda r: build_feature_row(r.to_dict()), axis=1, result_type='expand')

    X = rows[FEATURE_COLUMNS]
    y = df['is_fraud']
    return X, y


def fit_scaler_and_transform(X_train: pd.DataFrame, X_test: pd.DataFrame):
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[SCALE_COLUMNS] = scaler.fit_transform(X_train[SCALE_COLUMNS])
    X_test[SCALE_COLUMNS] = scaler.transform(X_test[SCALE_COLUMNS])

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, 'scaler.pkl'))
    return X_train, X_test


def apply_smote(X_train, y_train):
    print(f"Before SMOTE — fraud in train: {y_train.sum()} / {len(y_train)}")
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE  — fraud in train: {y_res.sum()} / {len(X_res)}")
    return X_res, y_res


from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, precision_recall_curve
)
import matplotlib.pyplot as plt


def train_model(X_train, y_train):
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,   # SMOTE already balanced
        eval_metric='aucpr',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def tune_threshold(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = f1_scores.argmax()
    best_threshold = thresholds[best_idx]

    print(f"\nDefault threshold (0.5):")
    print(classification_report(y_test, (probs >= 0.5).astype(int),
                                 target_names=['Legit', 'Fraud']))

    print(f"\nOptimal threshold ({best_threshold:.3f}):")
    print(classification_report(y_test, (probs >= best_threshold).astype(int),
                                 target_names=['Legit', 'Fraud']))

    print(f"AUC-ROC: {roc_auc_score(y_test, probs):.4f}")

    plt.figure(figsize=(8, 5))
    plt.plot(recalls, precisions, label='PR curve')
    plt.axvline(recalls[best_idx], color='red', linestyle='--',
                label=f'Best threshold = {best_threshold:.3f}')
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title('Precision-Recall curve — Sparkov fraud model')
    plt.legend(); plt.savefig(os.path.join(ARTIFACTS_DIR, 'pr_curve.png'), dpi=150)

    return float(best_threshold)


def save_artifacts(model, threshold):
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(ARTIFACTS_DIR, 'xgboost_model.pkl'))
    joblib.dump({'threshold': threshold, 'feature_columns': FEATURE_COLUMNS},
                os.path.join(ARTIFACTS_DIR, 'config.pkl'))
    print(f"Model and config saved to {ARTIFACTS_DIR}")


if __name__ == '__main__':
    train_path = os.path.join(DATA_DIR, 'fraudTrain.csv')
    test_path = os.path.join(DATA_DIR, 'fraudTest.csv')

    print("Loading + engineering train set...")
    X_train, y_train = load_and_engineer(train_path)

    print("Loading + engineering test set...")
    X_test, y_test = load_and_engineer(test_path)

    print("Scaling numeric features...")
    X_train, X_test = fit_scaler_and_transform(X_train, X_test)

    print("Applying SMOTE...")
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    print("Training XGBoost...")
    model = train_model(X_train_res, y_train_res)

    print("Tuning threshold...")
    threshold = tune_threshold(model, X_test, y_test)

    save_artifacts(model, threshold)