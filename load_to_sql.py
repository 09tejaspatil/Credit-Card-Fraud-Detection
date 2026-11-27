import sqlite3
import pandas as pd

df = pd.read_csv("data/creditcard.csv")
conn = sqlite3.connect("data/fraud.db")
df.to_sql("transactions", conn, if_exists="replace", index=False)

# Index on Class to speed up fraud queries
conn.execute("CREATE INDEX IF NOT EXISTS idx_class ON transactions(Class)")
conn.commit()
conn.close()
print("Loaded", len(df), "rows into fraud.db")

