
import pandas as pd
import joblib

df = pd.read_csv("dataset/sales_data.csv")

df["Date"] = pd.to_datetime(df["Date"])

model = joblib.load("model/sales_model.pkl")

features = joblib.load("model/features.pkl")

last_date = df["Date"].max()

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=180,
    freq="D"
)

future = pd.DataFrame()

future["Date"] = future_dates

future["Year"] = future["Date"].dt.year
future["Month"] = future["Date"].dt.month
future["Day"] = future["Date"].dt.day
future["DayOfWeek"] = future["Date"].dt.day_of_week
future["DayOfYear"] = future["Date"].dt.day_of_year
future["Quarter"] = future["Date"].dt.quarter
future["WeekOfYear"] = future["Date"].dt.isocalendar().week.astype(int)

future["Transactions"] = round(df["Transactions"].mean())

future["Predicted_Sales"] = model.predict(future[features])

monthly_forecast = (
    future.set_index("Date")["Predicted_Sales"]
    .resample("MS")
    .sum()
    .reset_index()
)

monthly_forecast.columns = [
    "Month",
    "Predicted_Sales"
]

monthly_forecast["Month"] = monthly_forecast["Month"].dt.strftime("%B %Y")

monthly_forecast["Predicted_Sales"] = monthly_forecast["Predicted_Sales"].round(2)

monthly_forecast.to_csv(
    "dataset/future_sales_forecast.csv",
    index=False
)

print("Future Sales Forecast Completed Successfully!")

print(monthly_forecast.to_string(index=False))

print(
    "Total Predicted Sales:",
    round(monthly_forecast["Predicted_Sales"].sum(), 2)
)

print("Forecast File Saved Successfully!")
