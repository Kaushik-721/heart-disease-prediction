import streamlit as st
import pandas as pd
import joblib

# Load model, scaler, and expected columns
model = joblib.load("Heart_prediction_model.pkl")
scaler = joblib.load("scaler.pkl")   
expected_columns = joblib.load("columns.pkl")  # should contain the list of feature names you showed

st.title("Heart Stroke Prediction by Kaushik")
st.markdown("Provide the following details:")

# Collect inputs
age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ['Male', 'Female'])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    # Step 1: Create raw input with default 0s
    raw_input = {col: 0 for col in expected_columns}

    # Step 2: Fill in numeric values
    raw_input['Age'] = age
    raw_input['RestingBP'] = resting_bp
    raw_input['Cholesterol'] = cholesterol
    raw_input['FastingBS'] = fasting_bs
    raw_input['MaxHR'] = max_hr
    raw_input['Oldpeak'] = oldpeak

    # Step 3: Encode Sex and ExerciseAngina as integers
    raw_input['Sex'] = 1 if sex == "Male" else 0
    raw_input['ExerciseAngina'] = 1 if exercise_angina == "Yes" else 0

    # Step 4: One-hot encode categorical values
    raw_input['ChestPainType_' + chest_pain] = 1
    raw_input['RestingECG_' + resting_ecg] = 1
    raw_input['ST_Slope_' + st_slope] = 1

    # Step 5: Convert to DataFrame
    input_df = pd.DataFrame([raw_input])

    # Step 6: Reorder columns to match training
    input_df = input_df[expected_columns]

    # Step 7: Scale numeric features
    scaled_input = scaler.transform(input_df)

    # Step 8: Prediction
    prediction = model.predict(scaled_input)[0]

    # Step 9: Show result
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
