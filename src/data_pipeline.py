"""Ingestion, cleaning and leak-free temporal splitting.

Key rule: nothing here is *fitted*. All fitted transforms (scaler, imputer)
live inside the sklearn Pipeline in train.py and see training rows only.
"""
import logging

import numpy as np
import pandas as pd

from src.config import DATA_PATH, FEATURES, TARGET, TIME_COL, TRAIN_FRAC, VAL_FRAC

log = logging.getLogger(__name__)


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    log.info("Loaded %d rows, %d cols", *df.shape)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-level features only (safe to apply anywhere).

    Hour of day is derived from the 'Time' offset (seconds since first txn).
    It uses only the row's own value, so there is no look-ahead.
    """
    out = df.copy()
    out["Hour"] = (out[TIME_COL] // 3600) % 24
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    log.info("Dropped %d exact duplicate rows", before - len(df))
    return df


def temporal_split(df: pd.DataFrame):
    """Split by time cutoff, never shuffled.

    The model is trained on the past and evaluated on the future, which is how
    it will be used in production. A random split would let the model see
    transactions from 'later' in the same fraud campaigns (look-ahead leakage).
    """
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    t_train = df[TIME_COL].quantile(TRAIN_FRAC)
    t_val = df[TIME_COL].quantile(TRAIN_FRAC + VAL_FRAC)
    train = df[df[TIME_COL] <= t_train]
    val = df[(df[TIME_COL] > t_train) & (df[TIME_COL] <= t_val)]
    test = df[df[TIME_COL] > t_val]
    return train, val, test, (t_train, t_val)


def leakage_audit(train, val, test, cutoffs) -> dict:
    """Simple, explicit checks that are printed into the report."""
    checks = {
        "train_max_time <= val_min_time": bool(train[TIME_COL].max() <= val[TIME_COL].min()),
        "val_max_time <= test_min_time": bool(val[TIME_COL].max() <= test[TIME_COL].min()),
        "no_row_overlap_train_test": len(
            pd.merge(train[FEATURES + [TARGET]], test[FEATURES + [TARGET]], how="inner")
        ) == 0,
        "target_not_in_features": TARGET not in FEATURES,
        "time_not_in_features": TIME_COL not in FEATURES,
    }
    return checks


def xy(df):
    return df[FEATURES], df[TARGET].astype(int).to_numpy()


def get_splits():
    df = add_features(clean(load_raw()))
    train, val, test, cut = temporal_split(df)
    summary = pd.DataFrame(
        {
            "rows": [len(train), len(val), len(test)],
            "frauds": [int(s[TARGET].sum()) for s in (train, val, test)],
            "fraud_rate_%": [round(100 * s[TARGET].mean(), 3) for s in (train, val, test)],
            "time_from_s": [int(s[TIME_COL].min()) for s in (train, val, test)],
            "time_to_s": [int(s[TIME_COL].max()) for s in (train, val, test)],
        },
        index=["train", "val", "test"],
    )
    return train, val, test, cut, summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tr, va, te, cut, summ = get_splits()
    print(summ)
    print(leakage_audit(tr, va, te, cut))
