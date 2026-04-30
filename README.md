# Real Estate Investment Advisor

A Machine Learning project to predict property investment potential and future price.

## Project Overview
This project helps real estate investors make data-driven decisions by:
- Predicting if a property is a Good Investment (Classification)
- Predicting property price after 5 years (Regression)

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn (Random Forest)
- MLflow
- Streamlit

## Project Structure
- 1_data_cleaning.py — Data cleaning and preprocessing
- 2_eda.py — Exploratory Data Analysis (20 charts)
- 3_model.py — ML Model training with MLflow tracking
- 4_app.py — Streamlit Web Application

## How to Run
1. Install dependencies:
   pip install pandas numpy matplotlib seaborn scikit-learn mlflow streamlit joblib

2. Run data cleaning:
   python 1_data_cleaning.py

3. Run EDA:
   python 2_eda.py

4. Train models:
   python 3_model.py

5. Run app:
   python -m streamlit run 4_app.py

## Dataset
India Housing Prices dataset with 2,50,000 properties across multiple states.

## Results
- Classification Accuracy: 100%
- Regression R2 Score: 1.0
