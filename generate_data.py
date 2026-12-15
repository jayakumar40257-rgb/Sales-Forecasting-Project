
import pandas as pd
import numpy as np
import os

np.random.seed(42)

dates = pd.date_range(
    start="2022-01-01",
    end=pd.Timestamp.today().normalize(),
    freq="D"
)

data = pd.DataFrame()

data["Date"] = dates

data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month
data["Day"] = data["Date"].dt.day
data["DayOfWeek"] = data["Date"].dt.day_of_week

data["Transactions"] = np.random.randint(
    70,
    150,
    size=len(data)
)

data["Sales"] = (
    10000
    + data["Transactions"] * 25
    + data["Month"] * 300
    + np.random.normal(0, 1500, len(data))
)

data["Sales"] = data["Sales"].clip(lower=1000).round(2)

os.makedirs("dataset", exist_ok=True)

data.to_csv(
    "dataset/sales_data.csv",
    index=False
)

print("Sales Dataset Created Successfully!")
print(data.head())
print("Total Records:", len(data))
print("Total Sales:", round(data["Sales"].sum(), 2))
print("Dataset End Date:", data["Date"].max())
