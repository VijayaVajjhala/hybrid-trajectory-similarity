import pandas as pd

DATASET_PATH = "data/raw/train.csv"

df = pd.read_csv(DATASET_PATH, nrows=5)

print("Dataset columns:")
print(df.columns.tolist())

print("\nSample records:")
print(df[["TRIP_ID", "TIMESTAMP", "POLYLINE"]].head())

print("\nData types:")
print(df.dtypes)