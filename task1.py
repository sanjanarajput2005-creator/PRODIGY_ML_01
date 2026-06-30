import pandas as pd

#datasheet load karo
data = pd.read_csv("train.csv")

print("Dataset Shape:",data.shape)
print("\nFirst 5 Rows:")
print(data.head())

#missing values
print("\nmissing values:")
print(data.isnull().sum().sort_values(ascending=False).head(10))

#Statistics
print("\nStatistics:")
print(data.describe())

print("\nmissing values:")
print(data.isnull().sum().sort_values(ascending=False).head(10))