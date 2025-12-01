import streamlit as st
import pandas as pd
import joblib

from babel.numbers import format_currency

st.set_page_config(page_title = "Prediksi Harga Rumah", layout = "centered")
st.title("Aplikasi Prediksi Harga Rumah")

@st.cache_resource
def load_assets():
  try:
    model = joblib.load("models/random_forest_regressor_model.pkl")
    feature_colums = joblib.load("models/feature_columns.pkl")
    feature_scaler = joblib.load("models/standard_scaler.pkl")
    price_scaler = joblib.load("models/price_scaler.pkl")
    return model, feature_colums, feature_scaler, price_scaler
  except:
    return None, None, None, None

# load asset
model, feature_colums, feature_scaler, price_scaler = load_assets()

if model is None:
  st.error("Gagal loading model")
else:
  st.markdown("""
  Masukan detail property di bawah ini untuk mendapatkan estimasi harga.
  Aplikasi ini menggunakan model machine learning untuk memberikan prediksi harga
  """)
