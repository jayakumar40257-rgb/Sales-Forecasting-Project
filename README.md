SALES FORECASTING USING MACHINE LEARNING

Project Overview

Sales Forecasting Using Machine Learning is a data analytics project developed to predict future sales using historical sales data.

This project uses the Random Forest Regressor algorithm to analyze historical sales patterns and generate future sales predictions. An interactive dashboard is developed using Streamlit to visualize sales trends, forecast results, and model performance.

Project Objectives

To analyze historical sales data.

To identify sales trends and patterns.

To develop a Machine Learning prediction model.

To predict future sales.

To evaluate the performance of the model.

To visualize sales information through an interactive dashboard.

Technologies Used

Python

Pandas

NumPy

Scikit-learn

Plotly

Streamlit

Joblib

Machine Learning Algorithm

Random Forest Regressor

Random Forest Regressor is used to learn patterns from historical sales data and estimate future sales values.

Project Features

Historical Sales Analysis

Daily Sales Analysis

Monthly Sales Analysis

Future Sales Forecasting

Model Performance Evaluation

Actual vs Predicted Sales Comparison

Feature Importance Analysis

Interactive Dashboard

Dataset Exploration

CSV Report Download

Project Structure

Sales_Forecasting_Project/
│
├── dashboard.py
├── generate_data.py
├── train_model.py
├── forecasting.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── sales_data.csv
│   └── future_sales_forecast.csv
│
└── model/
    ├── sales_model.pkl
    └── features.pkl

Dataset Description

The project uses simulated daily sales data for analysis and prediction.

Dataset columns:

Date – Sales transaction date

Year – Year of the record

Month – Month of the record

Day – Day of the month

DayOfWeek – Day of the week

Transactions – Number of transactions

Sales – Daily sales amount

Project Methodology

Data Generation – Generate historical sales data using Python.

Data Preprocessing – Prepare and organize the dataset.

Feature Engineering – Extract date-based features.

Model Training – Train the Random Forest Regressor.

Model Evaluation – Evaluate predictions using MAE, RMSE and R2 Score.

Sales Forecasting – Generate future sales predictions.

Dashboard Development – Display analysis and forecast results using Streamlit.

How to Run the Project

Step 1: Install Required Libraries

pip install -r requirements.txt

Step 2: Generate Sales Dataset

python generate_data.py

Step 3: Train the Machine Learning Model

python train_model.py

Step 4: Generate Future Sales Forecast

python forecasting.py

Step 5: Run the Dashboard

python -m streamlit run dashboard.py

Dashboard Sections

Executive Overview – Displays overall sales performance and key metrics.

Sales Analytics – Visualizes historical sales trends and transactions.

Forecast Center – Displays future sales predictions.

Model Evaluation – Shows model performance and prediction comparisons.

Data Explorer – Allows users to explore and download sales data.

Model Evaluation Metrics

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

R2 Score

These metrics are used to evaluate the prediction performance of the trained model.

Expected Outcome

The project provides an interactive platform to analyze historical sales data, understand sales trends, and estimate future sales using Machine Learning.

Note

This academic internship project uses simulated sales data for demonstration and learning purposes. Future sales predictions are estimates and are not guaranteed business outcomes.

Project Type

Academic Internship Project

Developed Using

Python | Machine Learning | Data Analytics | Streamlit
