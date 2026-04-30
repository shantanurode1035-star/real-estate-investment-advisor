# ============================================================
# STEP 3: ML MODELS + MLFLOW TRACKING
# Real Estate Investment Advisor
# ============================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             mean_absolute_error, mean_squared_error, r2_score)
import mlflow
import mlflow.sklearn
import os

# -- 1. Load Cleaned Data -------------------------------------
df = pd.read_csv('cleaned_data.csv')
print("Data Loaded:", df.shape)

# -- 2. Feature Engineering (Target Variables) ----------------

# Target 1: Future Price (Regression)
df['Future_Price_5yr'] = (df['Price_in_Lakhs'] * ((1 + 0.08) ** 5)).round(2)

# Target 2: Good Investment (Classification)
median_psf = df['Price_per_SqFt'].median()
df['Investment_Score'] = (
    (df['BHK'] >= 3).astype(int) +
    (df['Price_per_SqFt'] <= median_psf).astype(int) +
    (df['Parking_Space'] == 'Yes').astype(int) +
    (df['Security'] == 'Yes').astype(int) +
    (df['Availability_Status'] == 'Ready_to_Move').astype(int)
)
df['Good_Investment'] = (df['Investment_Score'] >= 3).astype(int)

print("Good Investment properties:", df['Good_Investment'].sum())
print("Future Price range:", df['Future_Price_5yr'].min(), "to", df['Future_Price_5yr'].max())

# -- 3. Encode Categorical Columns ----------------------------
print("Encoding categorical columns...")

le = LabelEncoder()
cat_cols = ['State', 'City', 'Locality', 'Property_Type',
            'Furnished_Status', 'Public_Transport_Accessibility',
            'Parking_Space', 'Security', 'Facing',
            'Owner_Type', 'Availability_Status', 'Amenities']

for col in cat_cols:
    df[col + '_enc'] = le.fit_transform(df[col].astype(str))

print("Encoding done!")

# -- 4. Select Features ----------------------------------------
feature_cols = [
    'State_enc', 'City_enc', 'Locality_enc', 'Property_Type_enc',
    'BHK', 'Size_in_SqFt', 'Price_in_Lakhs', 'Price_per_SqFt',
    'Year_Built', 'Furnished_Status_enc', 'Floor_No', 'Total_Floors',
    'Age_of_Property', 'Nearby_Schools', 'Nearby_Hospitals',
    'Public_Transport_Accessibility_enc', 'Parking_Space_enc',
    'Security_enc', 'Facing_enc', 'Owner_Type_enc',
    'Availability_Status_enc'
]

X = df[feature_cols]
y_class = df['Good_Investment']
y_reg   = df['Future_Price_5yr']

# -- 5. Scale Features -----------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -- 6. Train/Test Split ---------------------------------------
X_train, X_test, yc_train, yc_test = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42)

_, _, yr_train, yr_test = train_test_split(
    X_scaled, y_reg, test_size=0.2, random_state=42)

print("Train size:", len(X_train), "| Test size:", len(X_test))

# =============================================================
# MODEL 1: CLASSIFICATION - Good Investment?
# =============================================================

print("Training Classification Model...")

mlflow.set_experiment("Real_Estate_Classification")

with mlflow.start_run(run_name="RandomForest_Classifier"):

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, yc_train)

    yc_pred = clf.predict(X_test)

    acc = accuracy_score(yc_test, yc_pred)
    f1  = f1_score(yc_test, yc_pred)
    cm  = confusion_matrix(yc_test, yc_pred)

    print("Classification Results:")
    print("Accuracy :", round(acc * 100, 2), "%")
    print("F1 Score :", round(f1, 4))
    print("Confusion Matrix:")
    print(cm)

    mlflow.log_param("model", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)
    mlflow.sklearn.log_model(clf, "classification_model")

    print("MLflow logged for Classification!")

# =============================================================
# MODEL 2: REGRESSION - Future Price Prediction
# =============================================================

print("Training Regression Model...")

mlflow.set_experiment("Real_Estate_Regression")

with mlflow.start_run(run_name="RandomForest_Regressor"):

    reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    reg.fit(X_train, yr_train)

    yr_pred = reg.predict(X_test)

    mae  = mean_absolute_error(yr_test, yr_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
    r2   = r2_score(yr_test, yr_pred)

    print("Regression Results:")
    print("MAE  :", round(mae, 2), "Lakhs")
    print("RMSE :", round(rmse, 2), "Lakhs")
    print("R2   :", round(r2, 4))

    mlflow.log_param("model", "RandomForestRegressor")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2_score", r2)
    mlflow.sklearn.log_model(reg, "regression_model")

    print("MLflow logged for Regression!")

# -- 7. Save Models --------------------------------------------
import joblib
os.makedirs('models', exist_ok=True)

joblib.dump(clf,          'models/classifier.pkl')
joblib.dump(reg,          'models/regressor.pkl')
joblib.dump(scaler,       'models/scaler.pkl')
joblib.dump(feature_cols, 'models/feature_cols.pkl')

print("Models saved in models folder!")
print("ALL DONE! Models trained and saved successfully!")
print("To see MLflow UI, run: mlflow ui")
print("Then open: http://localhost:5000")