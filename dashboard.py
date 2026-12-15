
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Customer Intelligence",
    page_icon="🛍️",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("customer_segments.csv")

data = load_data()

if "CustomerSegment" not in data.columns:
    st.error("CustomerSegment column is missing. Please run main.py first.")
    st.stop()

st.markdown("""
<style>
.stApp {
    background: #101426;
    color: white;
}
.block-container {
    padding-top: 2rem;
}
h1, h2, h3, p, label {
    color: white !important;
}
[data-testid="stMetric"] {
    background: #202943;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #394463;
}
[data-testid="stMetricValue"] {
    color: #55D6BE !important;
}
</style>
""", unsafe_allow_html=True)

st.title("🛍️ CUSTOMER INTELLIGENCE")
st.subheader("Understand Customers. Discover Shopping Patterns.")
st.caption("Customer Segmentation | E-commerce Analytics | Shopping Behaviour")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Overview",
    "👥 Customer Insights",
    "📊 Shopping Patterns",
    "🔍 Customer Explorer"
])

with tab1:
    st.header("Business Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", len(data))
    c2.metric("Average Income", f"₹{data['AnnualIncome'].mean():,.0f}")
    c3.metric("Average Spending Score", f"{data['SpendingScore'].mean():.1f}")
    c4.metric("Customer Segments", data["CustomerSegment"].nunique())

    st.divider()

    left, right = st.columns(2)

    with left:
        category_data = data["PreferredCategory"].value_counts().reset_index()
        category_data.columns = ["Category", "Customers"]

        fig = px.pie(
            category_data,
            names="Category",
            values="Customers",
            hole=0.5,
            title="Customer Shopping Categories"
        )
        fig.update_layout(
            paper_bgcolor="#101426",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        segment_data = data["CustomerSegment"].value_counts().reset_index()
        segment_data.columns = ["Segment", "Customers"]

        fig = px.bar(
            segment_data,
            x="Segment",
            y="Customers",
            color="Segment",
            title="Customer Segment Distribution"
        )
        fig.update_layout(
            paper_bgcolor="#101426",
            plot_bgcolor="#101426",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Customer Insights")

    left, right = st.columns(2)

    with left:
        fig = px.histogram(
            data,
            x="Age",
            nbins=10,
            title="Customer Age Distribution",
            color_discrete_sequence=["#55D6BE"]
        )
        fig.update_layout(
            paper_bgcolor="#101426",
            plot_bgcolor="#101426",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.box(
            data,
            x="CustomerSegment",
            y="AnnualIncome",
            color="CustomerSegment",
            title="Income by Customer Segment"
        )
        fig.update_layout(
            paper_bgcolor="#101426",
            plot_bgcolor="#101426",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Segment Details")

    summary = data.groupby("CustomerSegment").agg(
        Total_Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("AnnualIncome", "mean"),
        Average_Spending=("SpendingScore", "mean")
    ).round(2)

    st.dataframe(summary, use_container_width=True)

with tab3:
    st.header("Shopping Behaviour Analysis")

    left, right = st.columns(2)

    with left:
        category = data.groupby("PreferredCategory")[
            "PurchaseFrequency"
        ].sum().reset_index()

        fig = px.bar(
            category,
            x="PreferredCategory",
            y="PurchaseFrequency",
            color="PreferredCategory",
            title="Purchase Frequency by Category"
        )
        fig.update_layout(
            paper_bgcolor="#101426",
            plot_bgcolor="#101426",
            font_color="white",
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.scatter(
            data,
            x="AnnualIncome",
            y="SpendingScore",
            color="CustomerSegment",
            size="PurchaseFrequency",
            hover_data=["CustomerID"],
            title="Income vs Spending Behaviour"
        )
        fig.update_layout(
            paper_bgcolor="#101426",
            plot_bgcolor="#101426",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

    order = data.groupby("PreferredCategory")[
        "AverageOrderValue"
    ].mean().reset_index()

    fig = px.bar(
        order,
        x="PreferredCategory",
        y="AverageOrderValue",
        color="PreferredCategory",
        title="Average Order Value by Category"
    )
    fig.update_layout(
        paper_bgcolor="#101426",
        plot_bgcolor="#101426",
        font_color="white",
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Customer Explorer")

    search = st.text_input("Search Customer ID")

    categories = ["All"] + sorted(
        data["PreferredCategory"].dropna().unique().tolist()
    )

    segments = ["All"] + sorted(
        data["CustomerSegment"].dropna().unique().tolist()
    )

    category_filter = st.selectbox("Shopping Category", categories)
    segment_filter = st.selectbox("Customer Segment", segments)

    filtered = data.copy()

    if search:
        filtered = filtered[
            filtered["CustomerID"].astype(str).str.contains(
                search, case=False, na=False
            )
        ]

    if category_filter != "All":
        filtered = filtered[
            filtered["PreferredCategory"] == category_filter
        ]

    if segment_filter != "All":
        filtered = filtered[
            filtered["CustomerSegment"] == segment_filter
        ]

    st.metric("Matching Customers", len(filtered))

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Customer Report",
        data=csv,
        file_name="Customer_Insights_Report.csv",
        mime="text/csv"
    )

st.divider()
st.caption("Customer Intelligence Dashboard | Developed using Python & Streamlit")
