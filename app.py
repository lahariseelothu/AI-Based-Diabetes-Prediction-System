import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AI Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #100C2B, #241442, #302052);
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.stButton > button {
    background-color: #C56CF0;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}

.stDownloadButton > button {
    background-color: #16A085;
    color: white;
    border-radius: 10px;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background-color: #302052;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #76549A;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD FILES ----------------

@st.cache_resource
def load_files():
    model = joblib.load("diabetes_model.pkl")
    gender_encoder = joblib.load("gender_encoder.pkl")
    smoking_encoder = joblib.load("smoking_encoder.pkl")
    data = pd.read_csv("dataset/diabetes_prediction_dataset.csv")

    return model, gender_encoder, smoking_encoder, data


model, gender_encoder, smoking_encoder, data = load_files()

# ---------------- SESSION STORAGE ----------------

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_report" not in st.session_state:
    st.session_state.latest_report = None

# ---------------- TITLE ----------------

st.title("🩺 AI-Based Diabetes Prediction System")

st.write(
    "An educational machine-learning project "
    "for diabetes classification."
)

st.divider()

# ---------------- FINAL DASHBOARD ----------------

st.header("📊 Project Dashboard")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    total_predictions = len(history_df)

    diabetes_count = (
        history_df["Prediction"] == "Diabetes Predicted"
    ).sum()

    no_diabetes_count = (
        history_df["Prediction"] == "No Diabetes Predicted"
    ).sum()

    average_probability = history_df[
        "Estimated Model Probability (%)"
    ].mean()

else:
    total_predictions = 0
    diabetes_count = 0
    no_diabetes_count = 0
    average_probability = 0

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Predictions",
    total_predictions
)

c2.metric(
    "Diabetes Predicted",
    diabetes_count
)

c3.metric(
    "No Diabetes Predicted",
    no_diabetes_count
)

c4.metric(
    "Average Model Probability",
    f"{average_probability:.2f}%"
)

st.caption(
    "Dashboard statistics update using predictions made during this session."
)

st.divider()

# ---------------- PREDICTION FORM ----------------

st.header("📝 Enter Details")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            list(gender_encoder.classes_)
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=25
        )

        hypertension = st.selectbox(
            "Hypertension",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        heart_disease = st.selectbox(
            "Heart Disease",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col2:

        smoking_history = st.selectbox(
            "Smoking History",
            list(smoking_encoder.classes_)
        )

        bmi = st.number_input(
            "BMI",
            min_value=1.0,
            max_value=100.0,
            value=22.5
        )

        hba1c = st.number_input(
            "HbA1c Level",
            min_value=1.0,
            max_value=20.0,
            value=5.2
        )

        glucose = st.number_input(
            "Blood Glucose Level",
            min_value=1,
            max_value=500,
            value=100
        )

    submitted = st.form_submit_button(
        "🔍 Predict Diabetes",
        use_container_width=True
    )

# ---------------- MAKE PREDICTION ----------------

if submitted:

    input_data = pd.DataFrame([{
        "gender": gender_encoder.transform([gender])[0],
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_encoder.transform(
            [smoking_history]
        )[0],
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1] * 100

    prediction_text = (
        "Diabetes Predicted"
        if prediction == 1
        else "No Diabetes Predicted"
    )

    current_time = datetime.now().strftime(
        "%d-%m-%Y %I:%M:%S %p"
    )

    report = {
        "Date and Time": current_time,
        "Gender": gender,
        "Age": age,
        "Hypertension": hypertension,
        "Heart Disease": heart_disease,
        "Smoking History": smoking_history,
        "BMI": bmi,
        "HbA1c Level": hba1c,
        "Blood Glucose Level": glucose,
        "Prediction": prediction_text,
        "Estimated Model Probability (%)": round(probability, 2)
    }

    st.session_state.latest_report = report
    st.session_state.history.append(report)

    # Refresh the dashboard after a new prediction
    st.rerun()

# ---------------- DISPLAY RESULT ----------------

if st.session_state.latest_report is not None:

    report = st.session_state.latest_report

    st.divider()
    st.header("📋 Latest Prediction Result")

    if report["Prediction"] == "Diabetes Predicted":
        st.warning("The model predicts diabetes.")
    else:
        st.success("The model predicts no diabetes.")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Prediction",
            report["Prediction"]
        )

    with col2:
        st.metric(
            "Estimated Model Probability",
            f'{report["Estimated Model Probability (%)"]}%'
        )

    st.caption(
        "This is a machine-learning estimate, not a medical diagnosis."
    )

    # ---------------- DOWNLOAD REPORT ----------------

    st.subheader("📥 Download Prediction Report")

    report_df = pd.DataFrame([report])

    csv_data = report_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Report (CSV)",
        data=csv_data,
        file_name="diabetes_prediction_report.csv",
        mime="text/csv",
        use_container_width=True
    )

# ---------------- PREDICTION HISTORY ----------------

st.divider()
st.header("📚 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    history_csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Complete History",
        data=history_csv,
        file_name="diabetes_prediction_history.csv",
        mime="text/csv"
    )

else:

    st.info("No predictions have been made in this session yet.")

# ---------------- ANALYTICS ----------------

st.divider()
st.header("📈 Dataset Analytics")

col1, col2 = st.columns(2)

with col1:

    diabetes_counts = data["diabetes"].value_counts().reset_index()
    diabetes_counts.columns = ["Diabetes Status", "Count"]

    fig = px.pie(
        diabetes_counts,
        names="Diabetes Status",
        values="Count",
        title="Diabetes Distribution",
        color_discrete_sequence=["#C56CF0", "#16A085"]
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:

    fig2 = px.histogram(
        data,
        x="age",
        color="diabetes",
        title="Age Distribution",
        color_discrete_sequence=["#C56CF0", "#16A085"]
    )

    st.plotly_chart(fig2, use_container_width=True)

# ---------------- MODEL EVALUATION ----------------

st.divider()
st.header("🤖 Model Performance")

X = data.drop("diabetes", axis=1).copy()
y = data["diabetes"]

X["gender"] = gender_encoder.transform(X["gender"])
X["smoking_history"] = smoking_encoder.transform(
    X["smoking_history"]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
c2.metric("Precision", f"{precision * 100:.2f}%")
c3.metric("Recall", f"{recall * 100:.2f}%")
c4.metric("F1 Score", f"{f1 * 100:.2f}%")

matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

fig3 = px.imshow(
    matrix,
    text_auto=True,
    x=["Predicted 0", "Predicted 1"],
    y=["Actual 0", "Actual 1"],
    title="Confusion Matrix",
    color_continuous_scale="Purples"
)

st.plotly_chart(fig3, use_container_width=True)

# ---------------- ABOUT PROJECT ----------------

st.divider()
st.header("ℹ️ About Project")

st.write("""
**Project Name:** AI-Based Diabetes Prediction System

**Algorithm:** Random Forest Classifier

**Programming Language:** Python

**Libraries:** Pandas, Scikit-learn, Streamlit, Plotly

**Purpose:** Educational demonstration of machine-learning
classification using a diabetes dataset.
""")

st.warning(
    "This project is for educational purposes only. "
    "Predictions must not be used for medical diagnosis "
    "or treatment decisions."
)