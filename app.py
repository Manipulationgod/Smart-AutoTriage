import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

st.set_page_config(page_title="Smart AutoTriage", layout="wide")

st.title("Smart AutoTriage: Automotive Service Optimizer")
st.write("Predict servicing needs for overflow vehicles using Machine Learning.")

# --- 1. Sample Data Generation (315 Cars) ---
def generate_data(n_samples=315, seed=42):
    np.random.seed(seed)
    oil_qual = np.random.uniform(20, 100, n_samples)
    tire_press = np.random.uniform(24, 36, n_samples)
    ignition = np.random.uniform(50, 100, n_samples)
    mileage = np.random.uniform(5000, 120000, n_samples)
    
    # Logic: low oil, high mileage, or low ignition -> needs service
    risk = (100 - oil_qual) * 0.5 + (mileage / 1200) * 0.3 + (100 - ignition) * 0.2
    service_needed = np.where(risk > 45, "Yes", "No")
    
    return pd.DataFrame({
        "OilQual": oil_qual.round(2),
        "TirePressure": tire_press.round(2),
        "Ignition": ignition.round(2),
        "Mileage": mileage.round(0),
        "Service": service_needed
    })

# Prepare Data
df = generate_data(315, seed=42)
X = df[["OilQual", "TirePressure", "Ignition", "Mileage"]]
y = df["Service"]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# --- Sidebar Controls ---
st.sidebar.header("Model Settings")
model_choice = st.sidebar.selectbox("Select Active Model", ["kNN (NPTEL Baseline)", "Random Forest"])
k_val = st.sidebar.slider("Select k value (for kNN)", 1, 15, 5)

# Train Both Models for Comparison
knn_model = KNeighborsClassifier(n_neighbors=k_val)
knn_model.fit(X_train_scaled, y_train)
knn_preds = knn_model.predict(X_val_scaled)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_val)

# --- 1. Model Comparison Section ---
st.subheader("1. Model Comparison (kNN vs. Random Forest)")
m1, m2 = st.columns(2)
with m1:
    st.markdown("**kNN Classifier**")
    st.write(f"Accuracy: **{accuracy_score(y_val, knn_preds)*100:.2f}%** | Recall: **{recall_score(y_val, knn_preds, pos_label='Yes')*100:.2f}%**")
with m2:
    st.markdown("**Random Forest Classifier**")
    st.write(f"Accuracy: **{accuracy_score(y_val, rf_preds)*100:.2f}%** | Recall: **{recall_score(y_val, rf_preds, pos_label='Yes')*100:.2f}%**")

st.divider()

# --- 2. Live Single-Car Checker ---
st.subheader("2. Check a Single Car (Live Demo)")
col1, col2, col3, col4 = st.columns(4)
with col1:
    oil_in = st.number_input("Oil Quality (%)", 10, 100, 50)
with col2:
    tire_in = st.number_input("Tire Pressure (PSI)", 20, 40, 30)
with col3:
    ign_in = st.number_input("Ignition Timing (%)", 40, 100, 75)
with col4:
    mil_in = st.number_input("Mileage (km)", 1000, 200000, 50000)

if st.button("Check Service Status"):
    car_df = pd.DataFrame([[oil_in, tire_in, ign_in, mil_in]], columns=["OilQual", "TirePressure", "Ignition", "Mileage"])
    if model_choice == "kNN (NPTEL Baseline)":
        result = knn_model.predict(scaler.transform(car_df))[0]
    else:
        result = rf_model.predict(car_df)[0]
        
    if result == "Yes":
        st.error(f"Result ({model_choice}): Service REQUIRED! (Move to Priority Queue)")
    else:
        st.success(f"Result ({model_choice}): NO Service Needed (Car is healthy)")

st.divider()

# --- 3. Triage 135 Overflow Cars (CSV Upload + Chart + Download) ---
st.subheader("3. Overflow Queue Triage (135 Cars)")
uploaded_file = st.file_uploader("Upload CSV of overflow cars (Optional - columns: OilQual, TirePressure, Ignition, Mileage)", type=["csv"])

if uploaded_file is not None:
    overflow_df = pd.read_csv(uploaded_file)
else:
    st.info("Using simulated 135 overflow cars data. Upload your own CSV anytime.")
    overflow_df = generate_data(135, seed=99).drop(columns=["Service"])

features = overflow_df[["OilQual", "TirePressure", "Ignition", "Mileage"]]
if model_choice == "kNN (NPTEL Baseline)":
    overflow_preds = knn_model.predict(scaler.transform(features))
else:
    overflow_preds = rf_model.predict(features)

overflow_df["Predicted_Service"] = overflow_preds

urgent = (overflow_preds == "Yes").sum()
safe = (overflow_preds == "No").sum()

c1, c2, c3 = st.columns(3)
c1.metric("Total Overflow Cars", len(overflow_df))
c2.metric("Needs Urgent Service", urgent)
c3.metric("Safe / No Service", safe)

# Simple Visual Chart
chart_data = pd.DataFrame({"Count": [urgent, safe]}, index=["Needs Service (Yes)", "Safe (No)"])
st.bar_chart(chart_data)

st.dataframe(overflow_df.head(15), use_container_width=True)

# Download Report Button
csv_report = overflow_df.to_csv(index=False).encode("utf-8")
st.download_button("Download Full Triage Report (CSV)", csv_report, "triage_report.csv", "text/csv")

st.divider()
st.caption("Developed by Abhishek Kumar | 7th Semester B.Tech Project")