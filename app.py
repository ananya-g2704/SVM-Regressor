import streamlit as st
import pandas as pd
import joblib


# Load Model
model = joblib.load("models/svm_regressor.pkl")


# Title
st.title("SVM Regression App")


# Inputs
MedInc = st.slider("Median Income", 0.0, 15.0, 5.0)
HouseAge = st.slider("House Age", 1.0, 50.0, 20.0)
AveRooms = st.slider("Average Rooms", 1.0, 15.0, 5.0)
AveBedrms = st.slider("Average Bedrooms", 1.0, 5.0, 1.0)
Population = st.slider("Population", 1.0, 5000.0, 1000.0)


# Predict
if st.button("Predict Price"):

    input_data = pd.DataFrame({
        'MedInc': [MedInc],
        'HouseAge': [HouseAge],
        'AveRooms': [AveRooms],
        'AveBedrms': [AveBedrms],
        'Population': [Population]
    })

    prediction = model.predict(input_data)

    st.success(f"Predicted Price: ${prediction[0]:,.2f}")