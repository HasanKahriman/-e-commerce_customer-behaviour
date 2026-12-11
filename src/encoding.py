import pandas as pd

TARGET = "will_return"
CATEGORICAL = ["gender", "city", "membership_type", "satisfaction_level"]
# days_since_last_purchase defines the target, so it is removed from the features to avoid leakage
DROP = ["customer_id", "days_since_last_purchase", "segment", "favorite_category",
        "discount_ratio", "purchase_frequency"]


def create_target(df: pd.DataFrame, threshold: int = 30) -> pd.DataFrame:
    df = df.copy()
    df[TARGET] = (df["days_since_last_purchase"] <= threshold).astype(int)
    return df


def apply_encoding(df: pd.DataFrame):
    df = df.drop(columns=[c for c in DROP if c in df.columns])
    df = pd.get_dummies(df, columns=CATEGORICAL, drop_first=True, dtype=int)
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return X, y
