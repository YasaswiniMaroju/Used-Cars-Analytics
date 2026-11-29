# Used Cars Analytics

A data science project that explores used car prices and mileage patterns using Python, statistical analysis, data visualization, and machine learning.

## Project Overview

This project analyzes used car data to identify factors that influence selling prices and develops a machine learning model to estimate the selling price of a used car.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Joblib

## Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Machine Learning Model Building
6. Interactive Dashboard Development
7. Model Evaluation and Insights

## Machine Learning

A Random Forest Regressor was selected for price prediction.

| Metric | Result |
|---|---:|
| MAE | ₹74,961 |
| RMSE | ₹129,800 |
| R² Score | 0.9232 |

## Interactive Dashboard

Explore the deployed dashboard:

[Used Cars Analytics Dashboard](https://used-cars-analytics-8lgdkcztayxhwkfcweu39r.streamlit.app)

## Project Structure

- `app/` – Streamlit dashboard
- `notebooks/` – Data cleaning, EDA, feature engineering, and model building
- `data/processed/` – Processed datasets
- `models/` – Trained machine learning pipeline
- `requirements.txt` – Project dependencies