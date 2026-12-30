AI-Based Diabetes Prediction System

Project Overview

The AI-Based Diabetes Prediction System is a machine learning-based minor project that predicts the possibility of diabetes using user-provided health-related input values.

Technologies Used

- Python
- Pandas
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Plotly
- Joblib

Features

- Diabetes prediction using a trained machine learning model.
- User-friendly Streamlit interface.
- Prediction probability display.
- Prediction history during the current session.
- Dashboard with prediction statistics.
- Data visualizations.
- Model performance evaluation.
- Downloadable prediction reports in CSV format.

Machine Learning Algorithm

Random Forest Classifier.

Project Structure

- "app.py" – Streamlit application.
- "train_model.py" – Model training program.
- "diabetes_model.pkl" – Trained model.
- "gender_encoder.pkl" – Gender encoder.
- "smoking_encoder.pkl" – Smoking history encoder.
- "dataset/" – Dataset folder.
- "requirements.txt" – Required Python libraries.
- ".streamlit/" – Application theme configuration.

How to Run the Project

1. Install Python.

2. Install the required libraries:
   
   "pip install -r requirements.txt"

3. Run the application:
   
   "streamlit run app.py"

Project Purpose

This project demonstrates the use of machine learning for educational purposes.

Disclaimer

This application is an academic prototype and is not a medical diagnostic tool. Its predictions should not be used to make healthcare decisions.