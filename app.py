import streamlit as st
import pickle
import numpy as np

# ------------------------------
# Load trained model
# ------------------------------
with open("stock_price_model.pkl", "rb") as file:
    model = pickle.load(file)

# ------------------------------
# App UI
# ------------------------------
st.set_page_config(page_title="Stock Price Prediction App")

st.title("📈 Stock Price Prediction Mini App")
st.write("Predict **Closing Price** using a trained Machine Learning model")

st.markdown("---")

# ------------------------------
# User Inputs
# ------------------------------
open_price = st.number_input("Open Price", min_value=0.0, step=0.1)
high_price = st.number_input("High Price", min_value=0.0, step=0.1)
low_price = st.number_input("Low Price", min_value=0.0, step=0.1)
volume = st.number_input("Volume", min_value=0, step=1000)

# ------------------------------
# Prediction
# ------------------------------
if st.button("Predict Closing Price"):
    input_data = np.array([[open_price, high_price, low_price, volume]])
    prediction = model.predict(input_data)

    st.success(f"💰 Predicted Closing Price: ₹ {prediction[0]:.2f}")

st.markdown("---")

st.caption("⚠️ This model is for educational purposes only, not real trading.")
