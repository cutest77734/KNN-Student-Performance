
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

import os

# =====================================
# PAGE SETTINGS
# =====================================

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

# =====================================
# FILE PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(
    BASE_DIR,
    "student_performance.csv"
)

# =====================================
# LOAD DATASET
# =====================================

if not os.path.exists(CSV_PATH):
    st.error("student_performance.csv file not found!")
    st.stop()

df = pd.read_csv(CSV_PATH)

required_columns = [
    "Student ID",
    "Gender",
    "Age",
    "Study Hours",
    "Attendance",
    "Previous Marks",
    "Final Marks",
    "Result"
]

if not all(col in df.columns for col in required_columns):
    st.error("Dataset columns are incorrect!")
    st.stop()

# =====================================
# PREPARE FEATURES
# =====================================

features = [
    "Gender",
    "Age",
    "Study Hours",
    "Attendance",
    "Previous Marks"
]

X = df[features]
y = df["Result"]

# =====================================
# TRAIN KNN MODEL
# =====================================

@st.cache_resource
def train_model(data):

    X = data[features]
    y = data["Result"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    numerical_features = [
        "Age",
        "Study Hours",
        "Attendance",
        "Previous Marks"
    ]

    categorical_features = ["Gender"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                KNeighborsClassifier(n_neighbors=5)
            )
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy


try:
    model, accuracy = train_model(df)

except Exception as e:
    st.error(f"Model training error: {e}")
    st.stop()

# =====================================
# MODEL ACCURACY
# =====================================

st.subheader("📊 Model Performance")

st.metric(
    label="KNN Model Accuracy",
    value=f"{accuracy * 100:.2f}%"
)

st.write("Algorithm: K-Nearest Neighbors")
st.write("Training Data: 80%")
st.write("Testing Data: 20%")

st.divider()

# =====================================
# STUDENT INPUT
# =====================================

st.subheader("📝 Enter Student Information")

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

age = st.slider(
    "Student Age",
    14,
    18,
    16
)

study_hours = st.slider(
    "Daily Study Hours",
    0.0,
    8.0,
    3.0,
    0.1
)

attendance = st.slider(
    "Attendance (%)",
    0,
    100,
    75
)

previous_marks = st.slider(
    "Previous Marks",
    0,
    100,
    50
)

# =====================================
# PREDICTION
# =====================================

if st.button("Predict Student Result", type="primary"):

    input_data = pd.DataFrame(
        [[
            gender,
            age,
            study_hours,
            attendance,
            previous_marks
        ]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.subheader("🎯 Prediction Result")

    if prediction == "Pass":
        st.success("🎉 Student is predicted to PASS!")

    else:
        st.error("Student is predicted to FAIL!")

    st.write("Predicted Result:", prediction)

# =====================================
# DATASET DISPLAY
# =====================================

st.divider()

st.subheader("📁 Student Dataset")

st.write("Total Students:", len(df))

st.dataframe(
    df,
    use_container_width=True
)

# =====================================
# DOWNLOAD DATASET
# =====================================

st.download_button(
    label="Download Student Dataset",
    data=df.to_csv(index=False),
    file_name="student_performance.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "University Machine Learning Project | "
    "KNN Classification | Student Performance"
)

