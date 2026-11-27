import pandas as pd

df = pd.read_csv("data/creditcard.csv")
sample = pd.concat([
    df[df.Class == 1].head(50),
    df[df.Class == 0].sample(450, random_state=1)
])
sample.to_csv("data/sample_test.csv", index=False)
print("Created data/sample_test.csv with 500 rows (50 fraud, 450 normal).")

