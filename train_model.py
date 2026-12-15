
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("dataset/sales_data.csv")

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date")

df["DayOfYear"] = df["Date"].dt.day_of_year

df["Quarter"] = df["Date"].dt.quarter

df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "DayOfYear",
    "Quarter",
    "WeekOfYear",
    "Transactions"
]

X = df[features]

y = df["Sales"]

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/sales_model.pkl")

joblib.dump(features, "model/features.pkl")

print("Model Training Completed Successfully!")

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("Mean Absolute Error:", round(mae, 2))

print("Root Mean Squared Error:", round(rmse, 2))

print("R2 Score:", round(r2, 4))

print("Model Saved Successfully!")
