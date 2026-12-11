import pandas as pd


def calculate_spend_statistics(df: pd.DataFrame) -> dict:
    s = df["total_spend"]
    return {"Mean": round(s.mean(), 2), "Median": round(s.median(), 2),
            "Min": s.min(), "Max": s.max(), "Std": round(s.std(), 2)}


def purchase_frequency(df: pd.DataFrame) -> pd.Series:
    return df["items_purchased"].describe().round(2)


def revenue_by_membership(df: pd.DataFrame) -> pd.Series:
    return df.groupby("membership_type")["total_spend"].sum().sort_values(ascending=False)


def discount_comparison(df: pd.DataFrame) -> pd.Series:
    return df.groupby("discount_applied")["total_spend"].mean().round(2).rename({0: "No discount", 1: "Discount"})


def outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    q1, q3 = df["total_spend"].quantile([0.25, 0.75])
    iqr = q3 - q1
    return df[(df["total_spend"] < q1 - 1.5 * iqr) | (df["total_spend"] > q3 + 1.5 * iqr)]


def distribution_info(df: pd.DataFrame) -> dict:
    return {"Skewness": round(df["total_spend"].skew(), 3)}


def spend_items_correlation(df: pd.DataFrame) -> float:
    return round(df["items_purchased"].corr(df["total_spend"]), 3)
