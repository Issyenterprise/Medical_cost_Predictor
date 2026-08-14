import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ====================== Load the model ======================
model = joblib.load('random_forest_model.pkl')
features = joblib.load('features.pkl')

st.set_page_config(page_title="Medical Cost Predictor", page_icon="💊", layout="centered")

st.title("💊 Medical Insurance Cost Predictor")
st.markdown("Predict annual medical insurance charges based on personal information.")

st.divider()

# ====================== User Inputs ======================
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 30)
    sex = st.selectbox("Sex", ["male", "female"])
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
    children = st.slider("Number of Children", 0, 5, 0)

with col2:
    smoker = st.selectbox("Smoker", ["yes", "no"])
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

# ====================== Preprocess Input ======================
def preprocess_input(age, sex, bmi, children, smoker, region):
    # Create a dataframe with the same structure as training
    data = {
        'age': age,
        'sex': 1 if sex == 'male' else 0,
        'bmi': bmi,
        'children': children,
        'smoker': 1 if smoker == 'yes' else 0,
        'region_northwest': 1 if region == 'northwest' else 0,
        'region_southeast': 1 if region == 'southeast' else 0,
        'region_southwest': 1 if region == 'southwest' else 0,
    }
    
    df_input = pd.DataFrame([data])
    
    # Create interaction feature
    df_input['bmi_smoker'] = df_input['bmi'] * df_input['smoker']
    
    # Ensure column order matches training
    df_input = df_input[features]
    
    return df_input

# ====================== Prediction ======================
if st.button("Predict Medical Cost", type="primary"):
    input_df = preprocess_input(age, sex, bmi, children, smoker, region)
    
    prediction = model.predict(input_df)[0]
    
    st.success(f"### Estimated Annual Medical Cost: **${prediction:,.2f}**")
    
    st.info("""
    **Note:**  
    - This is an estimate based on the trained model.  
    - Actual costs can vary depending on many other factors.
    """)

st.divider()
st.caption("Built with Streamlit | Medical Cost Personal Dataset")