
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# --------------------------------
# STEP 1: LOAD THE DATASET
# --------------------------------

url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

df = pd.read_csv(url)

# Save original dataset
df.to_csv("raw_titanic.csv", index=False)

print("Original Dataset:")
print(df.head())

# --------------------------------
# STEP 2: EXPLORE THE DATA
# --------------------------------

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Shape:")
print(df.shape)

# --------------------------------
# STEP 3: SELECT USEFUL COLUMNS
# --------------------------------

df = df[
    ["survived", "pclass", "sex", "age",
     "sibsp", "parch", "fare", "embarked"]
].copy()

# Remove rows with missing target values
df.dropna(subset=["survived"], inplace=True)

# --------------------------------
# STEP 4: HANDLE MISSING VALUES
# --------------------------------

# Fill age using median
df["age"] = df["age"].fillna(df["age"].median())

# Fill fare using median
df["fare"] = df["fare"].fillna(df["fare"].median())

# Fill embarked using mode
df["embarked"] = df["embarked"].fillna(
    df["embarked"].mode()[0]
)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# --------------------------------
# STEP 5: VISUALIZE OUTLIERS
# --------------------------------

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["age"])
plt.title("Age Before Outlier Removal")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["fare"])
plt.title("Fare Before Outlier Removal")

plt.tight_layout()
plt.savefig("outliers_before.png")
plt.show()

# --------------------------------
# STEP 6: REMOVE OUTLIERS USING IQR
# --------------------------------

for column in ["age", "fare"]:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df = df[
        (df[column] >= lower_limit) &
        (df[column] <= upper_limit)
    ]

print("\nDataset Shape After Removing Outliers:")
print(df.shape)

# --------------------------------
# STEP 7: ENCODE CATEGORICAL DATA
# --------------------------------

df = pd.get_dummies(
    df,
    columns=["sex", "embarked"],
    drop_first=True,
    dtype=int
)

print("\nDataset After Encoding:")
print(df.head())

# --------------------------------
# STEP 8: STANDARDIZATION
# --------------------------------

numeric_columns = [
    "pclass", "age", "sibsp", "parch", "fare"
]

scaler = StandardScaler()

df[numeric_columns] = scaler.fit_transform(
    df[numeric_columns]
)

print("\nDataset After Standardization:")
print(df.head())

# --------------------------------
# STEP 9: VISUALIZE AFTER CLEANING
# --------------------------------

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["age"])
plt.title("Age After Outlier Removal")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["fare"])
plt.title("Fare After Outlier Removal")

plt.tight_layout()
plt.savefig("outliers_after.png")
plt.show()

# --------------------------------
# STEP 10: SAVE CLEANED DATASET
# --------------------------------

df.to_csv("cleaned_titanic.csv", index=False)

print("\nFinal Dataset Information:")
print(df.info())

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nDATA CLEANING AND PREPROCESSING COMPLETED!")
