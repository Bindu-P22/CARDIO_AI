
import pandas as pd

data = pd.read_csv("dataset/ECG_MultiClass_dataset.csv")

print("Dataset loaded successfully!")

print("\nFirst 5 records:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns)

print("\nMissing values:")
print(data.isnull().sum())

print("\nClass distribution:")
print(data["Class"].value_counts().sort_index())

print("\nDataset information:")
data.info()

