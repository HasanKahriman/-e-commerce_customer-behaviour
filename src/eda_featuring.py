import pandas as pd


def add_new_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["avg_basket"] = df["total_spend"] / df["items_purchased"]  # average spend per item
    df["purchase_frequency"] = df["items_purchased"]  # purchase frequency
    df["discount_ratio"] = df["discount_applied"]  # discount usage (0/1 per customer)
    df["favorite_category"] = df["membership_type"]  # no product category in the data -> membership type
    return df


def segment_customers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    spend_q75 = df["total_spend"].quantile(0.75)
    freq_q25, freq_med = df["items_purchased"].quantile([0.25, 0.5])
    days_q75, days_med = df["days_since_last_purchase"].quantile([0.75, 0.5])

    def rule(r):
        if r["days_since_last_purchase"] >= days_q75:
            return "Inactive"
        if r["total_spend"] >= spend_q75 and r["items_purchased"] >= freq_med:
            return "High Value"
        if r["items_purchased"] <= freq_q25 and r["days_since_last_purchase"] <= days_med:
            return "New"
        if r["discount_applied"] == 1:
            return "Discount Oriented"
        return "Regular"

    df["segment"] = df.apply(rule, axis=1)
    return df
