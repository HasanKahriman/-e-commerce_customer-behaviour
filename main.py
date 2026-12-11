import pandas as pd
from database.db_manager import DatabaseManager
from src.data_cleaning import load_and_inspect, clean_data
from src.eda_featuring import add_new_features, segment_customers
from src.encoding import create_target, apply_encoding
from src.visualization import plot_model_results, plot_feature_importance
from src.model_training import prepare_split, train_and_evaluate_models
from src.report import generate_final_report

pd.set_option("display.width", 200)

df = load_and_inspect("data/data.csv")
df = clean_data(df, "data/cleaned_data.csv")

db = DatabaseManager()
db.create_tables()
db.import_data_from_csv(df)
questions = {
    "1. Total number of orders": "SELECT COUNT(*) AS total FROM Orders;",
    "2. Top 10 customers by items purchased": "SELECT customer_id, items_purchased FROM Orders ORDER BY items_purchased DESC LIMIT 10;",
    "3. Best-selling categories (membership type)": "SELECT membership_type, SUM(items_purchased) AS items FROM Orders GROUP BY membership_type ORDER BY items DESC;",
    "4. Average order amount": "SELECT ROUND(AVG(total_spend), 2) AS average FROM Orders;",
    "5. Customers spending over 1000": "SELECT customer_id, total_spend FROM Orders WHERE total_spend > 1000 ORDER BY total_spend DESC;",
    "6. Total spend per customer (top 10)": "SELECT customer_id, SUM(total_spend) AS total FROM Orders GROUP BY customer_id ORDER BY total DESC LIMIT 10;",
}
for q, sql in questions.items():
    print(f"\n--- {q} ---")
    print(db.execute_query(sql).head(10))

df = add_new_features(df)
df = segment_customers(df)
print("\n--- Customer segments ---\n", df["segment"].value_counts())
print(df.groupby("segment")[["total_spend", "items_purchased", "days_since_last_purchase"]].mean().round(1))
df.to_csv("data/featured_data.csv", index=False)

df = create_target(df)
X, y = apply_encoding(df)
X_train, X_test, y_train, y_test = prepare_split(X, y)

results, matrices = train_and_evaluate_models(X_train, X_test, y_train, y_test)
plot_model_results(results)
plot_feature_importance(X_train, y_train, X.columns)
generate_final_report(results, matrices)
