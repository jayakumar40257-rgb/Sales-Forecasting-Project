
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Sales Intelligence",
    page_icon="📈",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
[data-testid="stMetricValue"] {
    color: #172554;
}
h1, h2, h3 {
    color: #172554;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("dataset/sales_data.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date")

@st.cache_data
def load_forecast():
    return pd.read_csv("dataset/future_sales_forecast.csv")

@st.cache_resource
def load_model():
    return joblib.load("model/sales_model.pkl")

@st.cache_resource
def load_features():
    return joblib.load("model/features.pkl")

try:
    df = load_data()
    forecast = load_forecast()
    model = load_model()
    features = load_features()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

df["DayOfYear"] = df["Date"].dt.day_of_year
df["Quarter"] = df["Date"].dt.quarter
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

split_index = int(len(df) * 0.8)
test_data = df.iloc[split_index:].copy()
X_test = test_data[features]
y_test = test_data["Sales"]
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

forecast_total = forecast["Predicted_Sales"].sum()

st.sidebar.title("SALES INTELLIGENCE")
st.sidebar.caption("Machine Learning Analytics Platform")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Sales Analytics",
        "Forecast Center",
        "Model Evaluation",
        "Data Explorer"
    ]
)

st.sidebar.divider()
st.sidebar.info("Sales Forecasting Project")

st.title("Sales Intelligence Dashboard")
st.caption("Historical Sales Analysis | Machine Learning | Future Forecasting")

if page == "Executive Overview":

    st.subheader("Business Performance Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Sales", f"₹{df['Sales'].sum():,.0f}")
    c2.metric("Average Daily Sales", f"₹{df['Sales'].mean():,.0f}")
    c3.metric("Total Transactions", f"{df['Transactions'].sum():,}")
    c4.metric("Forecast Sales", f"₹{forecast_total:,.0f}")

    st.divider()

    left, right = st.columns([2, 1])

    with left:
        st.subheader("Daily Sales Movement")

        daily = df.set_index("Date")["Sales"].resample("MS").sum().reset_index()

        fig = px.area(
            daily,
            x="Date",
            y="Sales",
            title="Monthly Sales Trend",
            template="plotly_white"
        )
        fig.update_traces(line_width=3)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Sales Distribution")

        fig = px.histogram(
            df,
            x="Sales",
            nbins=25,
            title="Daily Sales Distribution",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent Sales Records")
    st.dataframe(df.tail(10), use_container_width=True)

elif page == "Sales Analytics":

    st.subheader("Historical Sales Analysis")

    monthly = df.set_index("Date").resample("MS").agg({
        "Sales": "sum",
        "Transactions": "sum"
    }).reset_index()

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            monthly,
            x="Date",
            y="Sales",
            title="Monthly Revenue",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.line(
            monthly,
            x="Date",
            y="Transactions",
            title="Monthly Transactions",
            markers=True,
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sales by Day of Week")

    weekday = df.groupby("DayOfWeek")["Sales"].mean().reset_index()

    weekday_names = {
        0: "Monday",
        1: "Tuesday",
        2: "Wednesday",
        3: "Thursday",
        4: "Friday",
        5: "Saturday",
        6: "Sunday"
    }

    weekday["Day"] = weekday["DayOfWeek"].map(weekday_names)

    fig = px.bar(
        weekday,
        x="Day",
        y="Sales",
        title="Average Daily Sales by Weekday",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sales Statistics")

    st.dataframe(
        df[["Sales", "Transactions"]].describe(),
        use_container_width=True
    )

elif page == "Forecast Center":

    st.subheader("Future Sales Forecast")

    st.info("Forecasts are generated from simulated historical sales data using a Random Forest model.")

    c1, c2 = st.columns(2)

    c1.metric("Total Forecast Sales", f"₹{forecast_total:,.2f}")
    c2.metric("Forecast Period", f"{len(forecast)} Months")

    st.divider()

    forecast_display = forecast.copy()
    forecast_display["Predicted_Sales"] = forecast_display["Predicted_Sales"].round(2)

    fig = px.area(
        forecast_display,
        x="Month",
        y="Predicted_Sales",
        markers=True,
        title="Future Monthly Sales Projection",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast Details")
    st.dataframe(forecast_display, use_container_width=True)

    st.download_button(
        "Download Forecast CSV",
        forecast_display.to_csv(index=False),
        "Future_Sales_Forecast.csv",
        "text/csv"
    )

elif page == "Model Evaluation":

    st.subheader("Machine Learning Model Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Mean Absolute Error", f"{mae:,.2f}")
    c2.metric("Root Mean Squared Error", f"{rmse:,.2f}")
    c3.metric("R2 Score", f"{r2:.4f}")

    st.caption("Evaluation is based on the chronological 20% test split.")

    st.divider()

    comparison = pd.DataFrame({
        "Actual Sales": y_test.values,
        "Predicted Sales": predictions
    })

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=comparison["Actual Sales"],
        mode="lines",
        name="Actual Sales"
    ))

    fig.add_trace(go.Scatter(
        y=comparison["Predicted Sales"],
        mode="lines",
        name="Predicted Sales"
    ))

    fig.update_layout(
        title="Actual vs Predicted Sales",
        xaxis_title="Test Records",
        yaxis_title="Sales",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        comparison,
        x="Actual Sales",
        y="Predicted Sales",
        title="Actual vs Predicted Comparison",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

elif page == "Data Explorer":

    st.subheader("Sales Dataset Explorer")

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    date_range = st.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range

        filtered = df[
            (df["Date"].dt.date >= start_date) &
            (df["Date"].dt.date <= end_date)
        ]
    else:
        filtered = df.copy()

    st.metric("Filtered Sales", f"₹{filtered['Sales'].sum():,.2f}")
    st.metric("Filtered Records", len(filtered))

    st.dataframe(filtered, use_container_width=True)

    st.download_button(
        "Download Dataset",
        filtered.to_csv(index=False),
        "Sales_Dataset.csv",
        "text/csv"
    )

st.divider()

st.caption("Sales Forecasting Using Machine Learning | Academic Internship Project")
