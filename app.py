import streamlit as st
import pandas as pd
import joblib
import numpy as np


st.set_page_config(page_title="Food Delivery Time Predictor", layout="centered")


@st.cache_resource
def load_assets():
    # Loading the scaler and model from the uploaded pickle files
    scaler = joblib.load('bestmodel_scaler1.pkl')
    model = joblib.load('bestmodel_model.pkl')
    return scaler, model

try:
    scaler, model = load_assets()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


st.title("🍔 Food Delivery Time Prediction")
st.write("Enter the delivery details below to estimate the delivery time in minutes.")


col1, col2 = st.columns(2)

with col1:
    distance = st.number_input("Distance (km)", min_value=0.1, max_value=50.0, value=5.0, step=0.1)
    prep_time = st.number_input("Preparation Time (min)", min_value=1, max_value=120, value=15)
    courier_exp = st.number_input("Courier Experience (years)", min_value=0.0, max_value=20.0, value=2.0, step=0.5)
    traffic = st.selectbox("Traffic Level", options=["Low", "Medium", "High"])
    time_of_day = st.selectbox("Time of Day", options=["Morning", "Afternoon", "Evening", "Night"])

with col2:
    weather = st.selectbox("Weather Condition", options=["Clear", "Foggy", "Rainy", "Snowy", "Windy"])
    vehicle = st.selectbox("Vehicle Type", options=["Bike", "Scooter", "Car"])



traffic_map = {'Low': 0, 'Medium': 1, 'High': 2}
time_map = {'Morning': 0, 'Afternoon': 1, 'Evening': 2, 'Night': 3}


dist_per_prep = distance / (prep_time + 1)


input_data = {
    'Distance_km': distance,
    'Preparation_Time_min': prep_time,
    'Courier_Experience_yrs': courier_exp,
    'Traffic_Level_enc': traffic_map[traffic],
    'Time_of_Day_enc': time_map[time_of_day],
    'Distance_per_PrepTime': dist_per_prep,
    'Weather_Foggy': 1 if weather == 'Foggy' else 0,
    'Weather_Rainy': 1 if weather == 'Rainy' else 0,
    'Weather_Snowy': 1 if weather == 'Snowy' else 0,
    'Weather_Windy': 1 if weather == 'Windy' else 0,
    'Vehicle_Type_Car': 1 if vehicle == 'Car' else 0,
    'Vehicle_Type_Scooter': 1 if vehicle == 'Scooter' else 0
}


input_df = pd.DataFrame([input_data])


if st.button("Predict Delivery Time"):
    # Scale features
    X_scaled = scaler.transform(input_df)
    
    
    prediction = model.predict(X_scaled)
    
    
    st.success(f"### Estimated Delivery Time: {prediction[0]:.2f} minutes")
    
    st.info(f"Based on {distance} km distance and {traffic} traffic.")