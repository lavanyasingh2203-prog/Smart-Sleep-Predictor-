import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# -----------------------------
# 1. LOAD & PREPARE DATA
# -----------------------------
try:
    data = pd.read_csv("Dataset_for_sleep_prediction.csv")
    X = data.drop("SleepQuality", axis=1)
    y = data["SleepQuality"]

    # Split: 70% to train, 30% to test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

    # Train the Model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Check Accuracy
    test_preds = model.predict(X_test)
    error = mean_absolute_error(y_test, test_preds)

except FileNotFoundError:
    st.error("Error: 'Dataset_for_sleep_prediction.csv' not found. Please put the file in this folder.")
    st.stop()

# -----------------------------
# 2. UI DESIGN
# -----------------------------
st.set_page_config(page_title="Sleep Predictor", page_icon="🛌", layout="centered")

st.title("Smart Sleep Quality Predictor")
st.write("Predict your sleep quality based on lifestyle habits")

# Show model status in sidebar
st.sidebar.header("Model Status")
error = None
if error is not None:
    st.sidebar.info(f"Model Trained on 70% of data.\nAverage Error: {error:.2f} points")
else:
    st.sidebar.warning("Model not trained properly.")
st.markdown("---")

# -----------------------------
# 3. USER INPUT
# -----------------------------
st.sidebar.header("Your Lifestyle Metrics")
sleep_hours = st.sidebar.slider("Sleep Hours", 0, 12, 0)
screen_time = st.sidebar.slider("Screen Time (hrs)", 0, 10, 0)
caffeine = st.sidebar.slider("Caffeine Intake (cups)", 0, 10, 0)
stress = st.sidebar.slider("Stress Level (1-10)", 1, 10, 0)
exercise = st.sidebar.slider("Exercise (hrs)", 0, 6, 0)
noise = st.sidebar.slider("Noise Level (1-10)", 1, 10, 0)
schedule = st.sidebar.slider("Sleep Schedule (1-10)", 1, 10, 0)

# -----------------------------
# 4. PREDICTION LOGIC
# -----------------------------
if st.button("Predict Sleep Quality"):

    # Format input as a DataFrame to avoid warnings
    user_input_values = [[sleep_hours, screen_time, caffeine, stress, exercise, noise, schedule]]
    input_df = pd.DataFrame(user_input_values, columns=X.columns)

    # Make prediction
    raw_prediction = model.predict(input_df)[0]
    
    # Ensure score stays between 0 and 100
    prediction = int(raw_prediction)
    if prediction > 100: prediction = 100
    if prediction < 0: prediction = 0

    # Display Results
    st.subheader(f"Predicted Sleep Score: {prediction}/100")
    st.progress(prediction)

    if prediction > 75:
        st.success("Good Sleep Quality")
    elif prediction > 50:
        st.warning("Average Sleep Quality")
    else:
        st.error("Poor Sleep Quality")

    # -----------------------------
    # 5. SUGGESTIONS
    # -----------------------------
    st.markdown("### Suggestions:")
    
    col1, col2 = st.columns(2)
    with col1:
        if stress > 7: st.write("• Try meditation or relaxation")
        if screen_time > 4: st.write("• Reduce screen time before bed")
        if caffeine > 2: st.write("• Avoid caffeine at night")
            
    with col2:
        if exercise == 0: st.write("• Add some daily physical activity")
        if noise > 5: st.write("• Try to reduce bedroom noise")
        if schedule < 5: st.write("• Keep a consistent wake-up time")

    # Bonus: Celebration for good habits
    if (stress <= 7 and screen_time <= 4 and caffeine <= 2 and 
        exercise > 0 and noise <= 5 and schedule >= 5):
        st.balloons()
        st.write("Great lifestyle! Keep it up!")

# -----------------------------
# 6. FOOTER
# -----------------------------
st.markdown("---")