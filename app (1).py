
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 School Student Performance Prediction")

st.write(
    "Predict whether a student will Pass or Fail "
    "using the K-Nearest Neighbors (KNN) algorithm."
)

# Load model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "knn_model.pkl")
CSV_PATH = os.path.join(BASE_DIR, "student_performance.csv")

if not os.path.exists(MODEL_PATH):
    st.error("KNN model file not found!")
    st.stop()

if not os.path.exists(CSV_PATH):
    st.error("Student dataset file not found!")
    st.stop()

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
accuracy = saved_data["accuracy"]

# Model accuracy
st.subheader("📊 Model Performance")

st.metric(
    "KNN Model Accuracy",
    f"{accuracy * 100:.2f}%"
)

st.divider()

# Input section
st.subheader("Enter Student Information")

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

age = st.slider(
    "Age",
    14, 18, 16
)

study_hours = st.slider(
    "Daily Study Hours",
    0.0, 8.0, 3.0, 0.1
)

attendance = st.slider(
    "Attendance (%)",
    0, 100, 75
)

previous_marks = st.slider(
    "Previous Marks",
    0, 100, 50
)

# Prediction
if st.button("Predict Student Result", type="primary"):

    input_data = pd.DataFrame(
        [[
            gender,
            age,
            study_hours,
            attendance,
            previous_marks
        ]],
        columns=[
            "Gender",
            "Age",
            "Study Hours",
            "Attendance",
            "Previous Marks"
        ]
    )

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == "Pass":
        st.success("🎉 Student is predicted to PASS!")
    else:
        st.error("Student is predicted to FAIL.")

    st.write("Prediction:", prediction)

st.divider()

# Dataset preview
st.subheader("📁 Student Dataset")

df = pd.read_csv(CSV_PATH)

st.write("Total Students:", len(df))

st.dataframe(
    df,
    use_container_width=True
)

st.download_button(
    "Download Student Dataset",
    data=df.to_csv(index=False),
    file_name="student_performance.csv",
    mime="text/csv"
)

st.caption(
    "University Machine Learning Project | "
    "Algorithm: K-Nearest Neighbors"
)
