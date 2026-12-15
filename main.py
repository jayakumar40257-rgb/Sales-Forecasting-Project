import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import os

print("=" * 50)
print("CUSTOMER SEGMENTATION AND SHOPPING BEHAVIOUR ANALYSIS")
print("=" * 50)

os.makedirs("outputs", exist_ok=True)

data = pd.read_csv("dataset.csv")

print("\n1. DATASET LOADED SUCCESSFULLY")
print(data.head())

print("\n2. DATASET INFORMATION")
print(data.info())

print("\nDataset Shape:", data.shape)

print("\n3. DATA CLEANING")

print("Missing Values:")
print(data.isnull().sum())

print("Duplicate Rows:", data.duplicated().sum())

data = data.drop_duplicates()


for column in data.columns:

    if pd.api.types.is_numeric_dtype(data[column]):

        data[column] = data[column].fillna(
            data[column].median()
        )

    else:

        mode_value = data[column].mode()

        if not mode_value.empty:
            data[column] = data[column].fillna(
                mode_value[0]
            )

print("Data Cleaning Completed")


print("Data Cleaning Completed")

print("\n4. EXPLORATORY DATA ANALYSIS")

print("\nCustomer Age Analysis")
print(data["Age"].describe())

print("\nAnnual Income Analysis")
print(data["AnnualIncome"].describe())

print("\nSpending Score Analysis")
print(data["SpendingScore"].describe())

print("\nShopping Category Analysis")
print(data["PreferredCategory"].value_counts())

print("\n5. CUSTOMER SEGMENTATION")

features = [
    "Age",
    "AnnualIncome",
    "SpendingScore",
    "PurchaseFrequency",
    "AverageOrderValue",
    "OnlineVisits"
]

X = data[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

data["CustomerSegment"] = kmeans.fit_predict(X_scaled)

print("\nCustomer Segmentation Completed")
print(data[["CustomerID", "CustomerSegment"]])

print("\n6. CUSTOMER SEGMENT ANALYSIS")

segment_analysis = data.groupby("CustomerSegment").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Age=("Age", "mean"),
    Average_Income=("AnnualIncome", "mean"),
    Average_Spending_Score=("SpendingScore", "mean"),
    Average_Purchase_Frequency=("PurchaseFrequency", "mean"),
    Average_Order_Value=("AverageOrderValue", "mean")
)

print(segment_analysis.round(2))

print("\n7. SHOPPING BEHAVIOUR ANALYSIS")

category_analysis = data.groupby("PreferredCategory").agg(
    Total_Customers=("CustomerID", "count"),
    Average_Spending=("SpendingScore", "mean"),
    Average_Order_Value=("AverageOrderValue", "mean")
)

print(category_analysis.round(2))

plt.figure(figsize=(8, 5))

sns.histplot(data["Age"], bins=8, kde=True)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("outputs/age_distribution.png")
plt.close()

plt.figure(figsize=(8, 5))

sns.histplot(data["AnnualIncome"], bins=8, kde=True)

plt.title("Customer Annual Income Distribution")
plt.xlabel("Annual Income")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("outputs/income_distribution.png")
plt.close()

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="AnnualIncome",
    y="SpendingScore",
    hue="CustomerSegment",
    palette="Set1",
    s=100
)

plt.title("Customer Segmentation Analysis")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.tight_layout()
plt.savefig("outputs/customer_segments.png")
plt.close()

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="PreferredCategory",
    hue="PreferredCategory",
    legend=False
)

plt.title("Customer Shopping Categories")
plt.xlabel("Shopping Category")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("outputs/shopping_categories.png")
plt.close()


data.to_csv("customer_segments.csv", index=False)

with pd.ExcelWriter("customer_analysis.xlsx") as writer:

    data.to_excel(
        writer,
        sheet_name="Customer Data",
        index=False
    )

    segment_analysis.to_excel(
        writer,
        sheet_name="Segment Analysis"
    )

    category_analysis.to_excel(
        writer,
        sheet_name="Shopping Analysis"
    )

print("\n14. FINAL OUTPUT")

print("Customer Segments CSV Created")
print("Excel Report Created")
print("All Graphs Saved in Outputs Folder")

print("\nPROJECT COMPLETED SUCCESSFULLY!")
