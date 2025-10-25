import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# -------------------------------
# 1️⃣ Simple password-based login
# -------------------------------
st.set_page_config(page_title="Admin - Retrain Model", page_icon="⚙️")

st.sidebar.title("🔐 Admin Login")

password = st.sidebar.text_input("Enter admin password:", type="password")

# You can later store this securely in environment variables
ADMIN_PASSWORD = "smartcow@2025"

if password != ADMIN_PASSWORD:
    st.error("🚫 Unauthorized access. Please enter the correct admin password.")
    st.stop()  # Stop app execution if password is wrong

# -------------------------------
# 2️⃣ Main Admin Page Content
# -------------------------------
st.title("⚙️ Admin Dashboard - Model Retraining")
st.write("Welcome, authorized admin. You can retrain the Milk Yield Prediction model below.")

DATA_PATH = "../data/new_data_for_retraining.csv"
MODEL_OUTPUT_DIR = "../models"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    st.success("✅ Loaded data for retraining.")
    st.dataframe(df.head())
else:
    st.error("❌ No retraining data found in `data/new_data_for_retraining.csv`.")
    st.stop()

required_features = ['Age (months)', 'Weight (kg)', 'Feed Intake (kg/day)', 'Temperature (°C)', 'Humidity (%)']
target_column = 'Predicted Milk Yield (liters/day)'

if st.button("🚀 Retrain Model"):
    if all(col in df.columns for col in required_features + [target_column]):
        X = df[required_features]
        y = df[target_column]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        score = r2_score(y_test, preds)

        os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
        model_path = os.path.join(MODEL_OUTPUT_DIR, "rf_yield_model_v2.joblib")
        joblib.dump(model, model_path)

        st.success(f"🎉 Model retrained successfully! Saved as `{model_path}`")
        st.info(f"📈 New model R² score: {score:.3f}")
    else:
        st.error("⚠️ Missing required columns in data.")