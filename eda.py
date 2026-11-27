import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

conn = sqlite3.connect("data/fraud.db")

# 1. Class imbalance
q1 = """
SELECT Class,
COUNT(*) AS total,
ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM transactions), 3) AS pct
FROM transactions
GROUP BY Class;
"""
print("=== 1. Class Imbalance ===")
print(pd.read_sql(q1, conn))

# 2. Amount statistics: fraud vs normal
q2 = """
SELECT Class,
ROUND(AVG(Amount), 2) AS avg_amount,
ROUND(MAX(Amount), 2) AS max_amount,
ROUND(MIN(Amount), 2) AS min_amount
FROM transactions
GROUP BY Class;
"""
print("\n=== 2. Amount Statistics: Fraud vs Normal ===")
print(pd.read_sql(q2, conn))

# 3. Fraud by hour of day (Time is seconds since first transaction)
q3 = """
SELECT CAST(Time / 3600 AS INTEGER) % 24 AS hour_of_day,
COUNT(*) AS total_txn,
SUM(Class) AS fraud_txn,
ROUND(100.0 * SUM(Class) / COUNT(*), 3) AS fraud_rate_pct
FROM transactions
GROUP BY hour_of_day
ORDER BY fraud_rate_pct DESC;
"""
hourly = pd.read_sql(q3, conn)
print("\n=== 3. Fraud by Hour of Day ===")
print(hourly.head(10))

# 4. Fraud by amount bucket
q4 = """
SELECT CASE
WHEN Amount < 10 THEN '0-10'
WHEN Amount < 100 THEN '10-100'
WHEN Amount < 500 THEN '100-500'
ELSE '500+'
END AS amount_bucket,
COUNT(*) AS total_txn,
SUM(Class) AS fraud_txn,
ROUND(100.0 * SUM(Class) / COUNT(*), 3) AS fraud_rate_pct
FROM transactions
GROUP BY amount_bucket
ORDER BY fraud_rate_pct DESC;
"""
print("\n=== 4. Fraud by Amount Bucket ===")
print(pd.read_sql(q4, conn))

# Charts
df = pd.read_sql("SELECT * FROM transactions", conn)

plt.figure(figsize=(6, 4))
sns.countplot(x="Class", data=df)
plt.title("Class Distribution (0 = Normal, 1 = Fraud)")
plt.yscale("log")
plt.savefig("outputs/class_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 4))
sns.boxplot(x="Class", y="Amount", data=df[df.Amount < 1000])
plt.title("Transaction Amount by Class")
plt.savefig("outputs/amount_boxplot.png", dpi=150, bbox_inches="tight")
plt.close()

# Features most correlated with fraud
corr = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
plt.figure(figsize=(8, 8))
corr.plot(kind="barh")
plt.title("Feature Correlation with Fraud")
plt.savefig("outputs/correlation.png", dpi=150, bbox_inches="tight")
plt.close()

conn.close()
print("\nCharts successfully saved to outputs/")

