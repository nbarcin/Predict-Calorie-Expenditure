import warnings
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Calorie Expenditure Predictor",
    page_icon="🔥",
    layout="centered"
)

MODEL_PATH = Path(__file__).resolve().parent / "decision_tree.pkl"

EXPECTED_COLUMNS = [
    "Sex",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
    "BMI",
    "BMR",
    "Effort",
    "Temp_Diff",
    "Intensity",
    "Temp_per_Minute",
]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model


def build_features(sex, age, height, weight, duration, heart_rate, body_temp):
    # Training encoding:
    # male -> 0
    # female -> 1
    sex_encoded = 0 if sex.lower() == "male" else 1

    safe_duration = duration if duration != 0 else 1

    # Feature engineering
    bmi = weight / ((height / 100) ** 2)
    bmr = (10 * weight) + (6.25 * height) - (5 * age)
    effort = duration * heart_rate
    temp_diff = body_temp - 37.0
    intensity = heart_rate * body_temp
    temp_per_minute = body_temp / safe_duration

    data = {
        "Sex": [sex_encoded],
        "Age": [age],
        "Height": [height],
        "Weight": [weight],
        "Duration": [duration],
        "Heart_Rate": [heart_rate],
        "Body_Temp": [body_temp],
        "BMI": [bmi],
        "BMR": [bmr],
        "Effort": [effort],
        "Temp_Diff": [temp_diff],
        "Intensity": [intensity],
        "Temp_per_Minute": [temp_per_minute],
    }

    return pd.DataFrame(data)[EXPECTED_COLUMNS]


st.title("🔥 Calorie Expenditure Predictor")
st.write(
    "Enter the user's physical and exercise information to estimate calories burned."
)

with st.sidebar:
    st.header("About")
    st.write("This app uses a trained Decision Tree Regression model.")
    st.write("Feature engineering is applied automatically before prediction.")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model could not be loaded: {e}")
    st.stop()

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        sex = st.selectbox("Sex", ["Male", "Female"])
        age = st.number_input("Age", min_value=1, max_value=100, value=30, step=1)
        height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0, step=0.1)
        weight = st.number_input("Weight (kg)", min_value=20.0, max_value=250.0, value=70.0, step=0.1)

    with col2:
        duration = st.number_input("Duration (minutes)", min_value=0.0, max_value=500.0, value=30.0, step=1.0)
        heart_rate = st.number_input("Heart Rate", min_value=40.0, max_value=220.0, value=95.0, step=1.0)
        body_temp = st.number_input("Body Temperature (°C)", min_value=35.0, max_value=43.0, value=37.5, step=0.1)

    submitted = st.form_submit_button("Predict Calories")

if submitted:
    try:
        features = build_features(
            sex=sex,
            age=age,
            height=height,
            weight=weight,
            duration=duration,
            heart_rate=heart_rate,
            body_temp=body_temp,
        )

        prediction = model.predict(features)[0]

        st.subheader("Prediction Result")
        st.success(f"Estimated Calories Burned: {prediction:.2f}")

        with st.expander("Show engineered features"):
            st.dataframe(features, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
