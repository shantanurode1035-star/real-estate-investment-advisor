# ============================================================
# STEP 4: STREAMLIT WEB APP
# Real Estate Investment Advisor
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -- Page Config ----------------------------------------------
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="house",
    layout="wide"
)

# -- Load Models ----------------------------------------------
@st.cache_resource
def load_models():
    clf          = joblib.load('models/classifier.pkl')
    reg          = joblib.load('models/regressor.pkl')
    scaler       = joblib.load('models/scaler.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
    return clf, reg, scaler, feature_cols

clf, reg, scaler, feature_cols = load_models()

# -- Load Data for Dropdowns ----------------------------------
@st.cache_data
def load_data():
    return pd.read_csv('cleaned_data.csv')

df = load_data()

# -- Title ----------------------------------------------------
st.title("Real Estate Investment Advisor")
st.markdown("Fill in the property details below to check if it is a Good Investment and predict its future value.")
st.markdown("---")

# -- Input Form -----------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Location Details")
    state    = st.selectbox("State",    sorted(df['State'].unique()))
    city     = st.selectbox("City",     sorted(df[df['State'] == state]['City'].unique()))
    locality = st.selectbox("Locality", sorted(df[df['City'] == city]['Locality'].unique()))

with col2:
    st.subheader("Property Details")
    property_type = st.selectbox("Property Type", sorted(df['Property_Type'].unique()))
    bhk           = st.selectbox("BHK", sorted(df['BHK'].unique()))
    size          = st.number_input("Size (SqFt)", min_value=100, max_value=10000, value=1200, step=100)
    price         = st.number_input("Price (in Lakhs)", min_value=5.0, max_value=500.0, value=80.0, step=1.0)
    year_built    = st.number_input("Year Built", min_value=1970, max_value=2024, value=2010, step=1)
    floor_no      = st.number_input("Floor No", min_value=0, max_value=50, value=2, step=1)
    total_floors  = st.number_input("Total Floors", min_value=1, max_value=50, value=10, step=1)

with col3:
    st.subheader("Amenities & Features")
    furnished     = st.selectbox("Furnished Status",   sorted(df['Furnished_Status'].unique()))
    parking       = st.selectbox("Parking Space",      ['Yes', 'No'])
    security      = st.selectbox("Security",           ['Yes', 'No'])
    transport     = st.selectbox("Public Transport",   sorted(df['Public_Transport_Accessibility'].unique()))
    facing        = st.selectbox("Facing",             sorted(df['Facing'].unique()))
    owner_type    = st.selectbox("Owner Type",         sorted(df['Owner_Type'].unique()))
    availability  = st.selectbox("Availability",       sorted(df['Availability_Status'].unique()))
    schools       = st.slider("Nearby Schools",    0, 10, 3)
    hospitals     = st.slider("Nearby Hospitals",  0, 10, 2)
    amenities     = st.selectbox("Amenities",          sorted(df['Amenities'].unique()))

st.markdown("---")

# -- Predict Button -------------------------------------------
if st.button("Predict Now", use_container_width=True):

    # -- Encode inputs same way as training -------------------
    from sklearn.preprocessing import LabelEncoder

    df_temp = df.copy()

    le = LabelEncoder()

    cat_cols = ['State', 'City', 'Locality', 'Property_Type',
                'Furnished_Status', 'Public_Transport_Accessibility',
                'Parking_Space', 'Security', 'Facing',
                'Owner_Type', 'Availability_Status', 'Amenities']

    encoders = {}
    for col in cat_cols:
        le_temp = LabelEncoder()
        le_temp.fit(df_temp[col].astype(str))
        encoders[col] = le_temp

    def encode_value(col, val):
        try:
            return encoders[col].transform([str(val)])[0]
        except:
            return 0

    price_per_sqft = price / size if size > 0 else 0
    age_of_property = 2024 - year_built

    input_data = {
        'State_enc':                          encode_value('State', state),
        'City_enc':                           encode_value('City', city),
        'Locality_enc':                       encode_value('Locality', locality),
        'Property_Type_enc':                  encode_value('Property_Type', property_type),
        'BHK':                                bhk,
        'Size_in_SqFt':                       size,
        'Price_in_Lakhs':                     price,
        'Price_per_SqFt':                     price_per_sqft,
        'Year_Built':                         year_built,
        'Furnished_Status_enc':               encode_value('Furnished_Status', furnished),
        'Floor_No':                           floor_no,
        'Total_Floors':                       total_floors,
        'Age_of_Property':                    age_of_property,
        'Nearby_Schools':                     schools,
        'Nearby_Hospitals':                   hospitals,
        'Public_Transport_Accessibility_enc': encode_value('Public_Transport_Accessibility', transport),
        'Parking_Space_enc':                  encode_value('Parking_Space', parking),
        'Security_enc':                       encode_value('Security', security),
        'Facing_enc':                         encode_value('Facing', facing),
        'Owner_Type_enc':                     encode_value('Owner_Type', owner_type),
        'Availability_Status_enc':            encode_value('Availability_Status', availability),
    }

    input_df     = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)

    # -- Predictions ------------------------------------------
    investment_pred = clf.predict(input_scaled)[0]
    investment_prob = clf.predict_proba(input_scaled)[0][1]
    future_price    = reg.predict(input_scaled)[0]

    # -- Show Results -----------------------------------------
    st.markdown("## Prediction Results")

    res_col1, res_col2 = st.columns(2)

    with res_col1:
        st.markdown("### Investment Decision")
        if investment_pred == 1:
            st.success("GOOD INVESTMENT")
            st.write("This property is recommended for investment.")
        else:
            st.error("NOT A GOOD INVESTMENT")
            st.write("This property is not recommended for investment.")

        st.metric(
            label="Investment Confidence",
            value=f"{investment_prob * 100:.1f}%"
        )

    with res_col2:
        st.markdown("### Future Price Prediction")
        st.metric(
            label="Current Price",
            value=f"Rs. {price:.1f} Lakhs"
        )
        st.metric(
            label="Predicted Price after 5 Years",
            value=f"Rs. {future_price:.1f} Lakhs",
            delta=f"+{future_price - price:.1f} Lakhs"
        )
        st.write(f"Expected growth: {((future_price - price) / price * 100):.1f}% over 5 years")

    # -- Property Summary -------------------------------------
    st.markdown("---")
    st.markdown("### Property Summary")
    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:
        st.write(f"Location   : {locality}, {city}, {state}")
        st.write(f"Type       : {property_type} | BHK: {bhk}")
        st.write(f"Size       : {size} SqFt")
        st.write(f"Price/SqFt : Rs. {price_per_sqft:.0f}")

    with summary_col2:
        st.write(f"Furnished  : {furnished}")
        st.write(f"Parking    : {parking}")
        st.write(f"Security   : {security}")
        st.write(f"Transport  : {transport}")