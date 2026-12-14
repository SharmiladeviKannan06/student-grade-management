from pathlib import Path
import pandas as pd

DATA_FILE = Path(__file__).resolve().parents[1] / "student_performance.csv"

df = pd.read_csv(DATA_FILE)

print("FIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES AND NON-NULL COUNTS")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nDESCRIPTIVE STATISTICS")
print(df.describe())

print("\nINITIAL OBSERVATIONS")
print("1. Total rows:", df.shape[0])
print("2. Total columns:", df.shape[1])
print("3. Missing values:", df.isnull().sum().sum())
print("4. Average marks:", df["Marks"].mean())