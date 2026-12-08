import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("placement_model.pkl")

# 1. Display the title
st.title("Student Placement Predictor")
st.write("Adjust the sliders below to predict student placement outcome.")

# 2, 3, 4. Sliders for input features
study_hours = st.slider("Study Hours per Day", min_value=0.0, max_value=12.0, value=5.0, step=0.5)
attendance = st.slider("Attendance Percentage", min_value=0, max_value=100, value=75, step=1)
aptitude = st.slider("Aptitude Score (0–100)", min_value=0, max_value=100, value=65, step=1)

# 5. Button named Predict Placement
if st.button("Predict Placement"):
    input_data = pd.DataFrame(
        [[study_hours, attendance, aptitude]],
        columns=['Study_Hours', 'Attendance', 'Aptitude']
    )
    
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    
    # Calculate placement probability (Bonus Challenge)
    yes_index = list(model.classes_).index('Yes')
    placement_prob = probabilities[yes_index] * 100

    # 6. Display the predicted result
    if prediction == "Yes":
        st.success(f"Placed! (Placement Probability: {placement_prob:.2f}%)")
    else:
        st.warning(f"Not Placed (Placement Probability: {placement_prob:.2f}%)")
