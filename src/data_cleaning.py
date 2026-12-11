import pandas as pd

COLUMN_MAP = {
    "Customer ID": "customer_id", "Gender": "gender", "Age": "age", "City": "city",
    "Membership Type": "membership_type", "Total Spend": "total_spend",
    "Items Purchased": "items_purchased", "Average Rating": "average_rating",
    "Discount Applied": "discount_applied", "Days Since Last Purchase": "days_since_last_purchase",
    "Satisfaction Level": "satisfaction_level",
}


def load_and_inspect(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print("--- First 10 rows ---")
    print(df.head(10))
    print(f"\nRows: {df.shape[0]}, Columns: {df.shape[1]}")
    print("\n--- Data types ---")
    print(df.dtypes)
    print("\n--- Missing values ---")
    print(df.isnull().sum())
    numeric = df.select_dtypes(include="number").columns.tolist()
    categoric = df.select_dtypes(exclude="number").columns.tolist()
    print("\nNumeric variables:", numeric)
    print("Categorical variables:", categoric)
    return df


def handling_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].fillna(df[col].mode()[0])
    return df


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Discount Applied"] = df["Discount Applied"].astype(str).str.upper().map({"TRUE": 1, "FALSE": 0})
    return df


def handling_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    print("Duplicate rows:", df.duplicated().sum(), "| Duplicate customer IDs:", df["Customer ID"].duplicated().sum())
    df = df.drop_duplicates().drop_duplicates(subset="Customer ID")
    bad = (df["Total Spend"] <= 0) | (df["Items Purchased"] <= 0)
    print("Negative/invalid spend or item count:", bad.sum())
    return df[~bad]


def clean_data(df: pd.DataFrame, out_path: str) -> pd.DataFrame:
    df = handling_missing_values(df)
    df = convert_types(df)
    df = handling_invalid_values(df)
    df = df.rename(columns=COLUMN_MAP)
    df.to_csv(out_path, index=False)
    print(f"Cleaned data saved: {out_path} ({df.shape[0]} rows)")
    return df
