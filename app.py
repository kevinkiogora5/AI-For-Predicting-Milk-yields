import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

# -----------------------------
# Paths and constants
# -----------------------------
MODEL_PATH = "rf_yield_model.joblib"
DATA_DIR = "data"
SAMPLE_DATA_PATH = os.path.join(DATA_DIR, "cleaned_cow_data.xlsx")
RETRAIN_DATA_PATH = os.path.join(DATA_DIR, "new_data_for_retraining.csv")

# -----------------------------
# Load trained model
# -----------------------------
if not os.path.exists(MODEL_PATH):
    st.error("❌ Trained model file not found! Please ensure 'rf_yield_model.joblib' is in the project folder.")
    st.stop()
else:
    model = joblib.load(MODEL_PATH)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🐄 Dairy Milk Yield Prediction App")
st.write("Upload cow performance data or use the sample dataset to predict daily milk yield.")
st.sidebar.header("📂 Data Input Options")

uploaded_file = st.sidebar.file_uploader(
    "Upload your dataset (Excel or CSV)", type=["xlsx", "csv"]
)

# -----------------------------
# Function to load dataset
# -----------------------------
def load_data():
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file, engine="openpyxl")
            st.success("✅ Successfully loaded your uploaded dataset.")
            return df
        except Exception as e:
            st.error(f"❌ Error loading file: {e}")
            return None
    else:
        if os.path.exists(SAMPLE_DATA_PATH):
            df = pd.read_excel(SAMPLE_DATA_PATH, engine="openpyxl")
            st.info("ℹ️ No file uploaded — using sample dataset from `data/` folder.")
            return df
        else:
            st.error("⚠️ No file uploaded and no sample dataset found in `data/` folder.")
            return None

# -----------------------------
# Load and display data
# -----------------------------
df = load_data()

if df is not None:
    st.subheader("📊 Preview of Dataset")
    st.dataframe(df.head())

    # Define required features
    required_features = [
        'Age (months)',
        'Weight (kg)',
        'Feed Intake (kg/day)',
        'Temperature (°C)',
        'Humidity (%)'
    ]

    if all(col in df.columns for col in required_features):
        # Perform prediction
        X = df[required_features]
        predictions = model.predict(X)

        df["Predicted Milk Yield (liters/day)"] = predictions
        df["Prediction Timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        st.subheader("🧮 Predicted Results")
        st.dataframe(df)

        # -----------------------------
        # Save results for retraining
        # -----------------------------
        os.makedirs(DATA_DIR, exist_ok=True)

        if os.path.exists(RETRAIN_DATA_PATH):
            existing_data = pd.read_csv(RETRAIN_DATA_PATH)
            combined_data = pd.concat([existing_data, df], ignore_index=True)
        else:
            combined_data = df.copy()

        combined_data.to_csv(RETRAIN_DATA_PATH, index=False)
        st.success("📁 Prediction data appended to 'data/new_data_for_retraining.csv' for future model retraining.")

        # -----------------------------
        # Download prediction results
        # -----------------------------
        output_file = "predicted_milk_yield.xlsx"
        df.to_excel(output_file, index=False, engine="openpyxl")

        with open(output_file, "rb") as f:
            st.download_button("📥 Download Results", f, file_name=output_file)

    else:
        missing = [f for f in required_features if f not in df.columns]
        st.error(f"⚠️ Missing required columns: {', '.join(missing)}")
