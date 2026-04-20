import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Stress Dashboard", layout="wide")

# -----------------------------
# Title
# -----------------------------
st.title("Mental Health & Stress Detection System")
st.markdown("### Predict, Analyze & Visualize Stress Levels")

# -----------------------------
# Load & Clean Dataset
# -----------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("stress_dataset.csv")
    
    # Clean Column Names
    data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_").str.replace("?", "", regex=False)
    
    # Drop rows with missing values
    data = data.dropna()
    
    # Categorical Encoding (Convert Yes/No and Gender to 1/0)
    binary_mapping = {"Yes": 1, "No": 0, "Female": 1, "Male": 0}
    for col in ['choose_your_gender', 'marital_status', 'do_you_have_depression', 
                'do_you_have_anxiety', 'do_you_have_panic_attack', 
                'did_you_seek_any_specialist_for_a_treatment']:
        if col in data.columns:
            data[col] = data[col].map(binary_mapping)
            
    # Convert 'Year of Study' and 'CGPA' from text to numbers
    if 'your_current_year_of_study' in data.columns:
        data['your_current_year_of_study'] = data['your_current_year_of_study'].astype(str).str.extract(r'(\d+)').astype(float)
    if 'what_is_your_cgpa' in data.columns:
        data['what_is_your_cgpa'] = data['what_is_your_cgpa'].astype(str).str.extract(r'(\d+\.\d+|\d+)').astype(float)
        
    # Drop non-numeric columns that ML models can't process
    ml_data = data.drop(columns=['timestamp', 'what_is_your_course'], errors='ignore')
    
    return data, ml_data

raw_data, ml_data = load_data()

# Show dataset
st.subheader("📁 Dataset Preview (Cleaned for ML)")
st.dataframe(ml_data.head())

# -----------------------------
# Target Creation
# -----------------------------
study_col = "your_current_year_of_study"

# Create stress_level if missing (using your original logic mapped to the year column)
if "stress_level" not in ml_data.columns:
    st.info("ℹ️ 'stress_level' generated automatically based on study year for demonstration.")
    ml_data["stress_level"] = ml_data[study_col].apply(
        lambda x: 1 if x < 2 else (2 if x < 4 else 3)
    )

# -----------------------------
# Features & Target
# -----------------------------
X = ml_data.drop(columns=["stress_level"])
y = ml_data["stress_level"]

# -----------------------------
# Scaling & Model Training
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression()
model.fit(X_scaled, y)

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("📊 Enter Your Details")

# Create custom UI elements for a better user experience
gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
age = st.sidebar.slider("Age", int(X['age'].min()), int(X['age'].max()), 20)
study_year = st.sidebar.slider("Year of Study", 1, 4, 2)

# UPDATED: CGPA is now on a 10-point scale
cgpa = st.sidebar.slider("CGPA (10-Point Scale)", 0.0, 10.0, 7.5, step=0.1)

marital = st.sidebar.selectbox("Marital Status", ["No", "Yes"])
depression = st.sidebar.selectbox("Do you have Depression?", ["No", "Yes"])
anxiety = st.sidebar.selectbox("Do you have Anxiety?", ["No", "Yes"])
panic = st.sidebar.selectbox("Do you have Panic attacks?", ["No", "Yes"])
specialist = st.sidebar.selectbox("Sought Specialist Treatment?", ["No", "Yes"])

# CONVERSION: Convert the 10-point CGPA back to a 4-point scale for the model
converted_cgpa = (cgpa / 10.0) * 4.0

# Map inputs back to numeric format matching X.columns
input_data = np.array([[
    1 if gender == "Female" else 0,
    age,
    study_year,
    converted_cgpa, # Using the converted value here
    1 if marital == "Yes" else 0,
    1 if depression == "Yes" else 0,
    1 if anxiety == "Yes" else 0,
    1 if panic == "Yes" else 0,
    1 if specialist == "Yes" else 0
]])

# -----------------------------
# Prediction
# -----------------------------
st.subheader("🔮 Stress Prediction")

if st.button("Predict Stress Level"):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.success("🟢 Low Stress 😊")
    elif prediction == 2:
        st.warning("🟡 Medium Stress 😐")
    else:
        st.error("🔴 High Stress 😰")

# -----------------------------
# Charts Section
# -----------------------------
col1, col2 = st.columns(2)

# Stress Distribution
with col1:
    st.subheader("📊 Stress Level Distribution")
    fig1, ax1 = plt.subplots()
    y.value_counts().sort_index().plot(kind='bar', color=['#2ecc71', '#f1c40f', '#e74c3c'], ax=ax1)
    ax1.set_xlabel("Stress Level")
    ax1.set_ylabel("Count")
    ax1.set_xticklabels(["Low", "Medium", "High"], rotation=0)
    st.pyplot(fig1)

# Study vs Stress
with col2:
    st.subheader("📈 Study Year vs Stress Level")
    fig2, ax2 = plt.subplots()
    # Adding a bit of noise (jitter) to the scatter plot so dots don't completely overlap
    jitter_x = ml_data[study_col] + np.random.normal(0, 0.1, size=len(ml_data))
    jitter_y = y + np.random.normal(0, 0.1, size=len(y))
    ax2.scatter(jitter_x, jitter_y, alpha=0.5)
    ax2.set_xlabel("Year of Study")
    ax2.set_ylabel("Stress Level")
    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(["Low", "Medium", "High"])
    st.pyplot(fig2)

# -----------------------------
# Clustering
# -----------------------------
st.subheader("🧩 Student Clustering (K-Means)")

kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
clusters = kmeans.fit_predict(X_scaled)

ml_data["cluster"] = clusters

fig3, ax3 = plt.subplots()

# Auto pick the first two columns for clustering visualization (Gender vs Age)
if len(X.columns) >= 2:
    scatter = ax3.scatter(ml_data[X.columns[1]], ml_data[X.columns[3]], c=clusters, cmap='viridis', alpha=0.7)
    ax3.set_xlabel("Age")
    ax3.set_ylabel("CGPA (Original 4.0 Scale)")
    plt.colorbar(scatter, ax=ax3, label="Cluster")

st.pyplot(fig3)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("Streamlit")