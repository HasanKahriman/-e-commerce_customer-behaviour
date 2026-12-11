import sqlite3
import pandas as pd

class DatabaseManager:
    def __init__(self, db_path="database/customers.db"):
        self.db_path = db_path

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def create_tables(self):
        conn = self.get_connection()
        conn.execute("DROP TABLE IF EXISTS Orders")
        conn.execute("""CREATE TABLE Orders(
                        customer_id INTEGER PRIMARY KEY,
                        gender TEXT, age INTEGER, city TEXT, membership_type TEXT,
                        total_spend REAL, items_purchased INTEGER, average_rating REAL,
                        discount_applied INTEGER, days_since_last_purchase INTEGER,
                        satisfaction_level TEXT)""")
        conn.commit()
        conn.close()
        print("The database and table were created successfully.")

    def import_data_from_csv(self, df: pd.DataFrame):
        conn = self.get_connection()
        df.to_sql("Orders", conn, if_exists="append", index=False)
        conn.close()
        print(f"{len(df)} records were imported into the table.")

    def execute_query(self, query: str) -> pd.DataFrame:
        conn = self.get_connection()
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
