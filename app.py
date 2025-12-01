import streamlit as st
import pandas as pd
# import joblib
import pickle

from babel.numbers import format_currency

st.set_page_config(page_title = "Prediksi Harga Rumah", layout = "centered")
st.title("Aplikasi Prediksi Harga Rumah")

@st.cache_resource
def load_assets():
  try:
    #model = joblib.load("models/random_forest_regressor_model.pkl")
    #feature_colums = joblib.load("models/feature_columns.pkl")
    #feature_scaler = joblib.load("models/standard_scaler.pkl")
    #price_scaler = joblib.load("models/price_scaler.pkl")
    with open("models/random_forest_regressor_model.pkl", 'rb') as file:
      model = pickle.load(file)

    with open("models/feature_columns.pkl", 'rb') as file:
      feature_colums = pickle.load(file)

    with open("models/standard_scaler.pkl", 'rb') as file:
      feature_scaler = pickle.load(file)    

    with open("models/price_scaler.pkl", 'rb') as file:
      price_scaler = pickle.load(file)
      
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
  
  with st.form('prediction_form'):
    st.header('Masukan detail property')

    col1, col2 = st.columns(2)
    with col1:
      area = st.number_input("Luas tanah (m2)", min_values=30.0,
                             max_value=1000.0, value=120.0, step=10.0)
      bedrooms = st.number_input("Jumlah kamar tidur", min_values=1,
                             max_value=10, value=3, step=1)
      garage = st.number_input("Kapasitas garasi (mobil)", min_values=0,
                             max_value=5, value=1, step=1)
      
    with col2:
      building_area = st.number_input("Luas bangunan (m2)", min_values=30.0,
                             max_value=800.0, value=90.0, step=10.0)
      bathrooms = st.number_input("Jumlah kamar mandi", min_values=1,
                             max_value=8, value=1, step=1)
      city = st.select_box("Kota", ('Jakarta Selatan', 'Jakarta Timur',
                                    'Jakarta Barat', 'Depok', 'Bogor', 
                                    'Bekasi', 'Tangerang', 'Tangerang Selatan'))
      
    submit_button = st.form_submit_button(label="Prediksi")
  
  if submit_button:
    try:
      input_data = {
          'area': [area],
          'building_area': [building_area],
          'bedrooms': [bedrooms],
          'bathrooms': [bathrooms],
          'city': [city],
          'garage': [garage],
      }

      input_df = pd.DataFrame(input_data)
      input_df[['area', 'building_area']] = feature_scaler.transform(
          input_df[['area', 'building_area']]
      )
      input_df = pd.get_dummies(input_df, columns = ['city', 'bedrooms', 'bathrooms', 'garage'],
                                          prefix = ['City', 'Bedroom', 'Bathroom', 'Garage'])
      
      input_processed = input_df.reindex(columns=feature_columns, fill_value=0)

      scaled_prediction = model.predict(input_processed)
      original_price = price_scaler.inverse_transform(scaled_prediction.reshape(-1, 1))[0][0] * 1000000
      #st.error(f'{scaled_prediction}')
      original_price = format_currency(original_price, "IDR", locale="id_ID")

      st.success('Prediksi berhasil')
      st.metric(
          label="Estimasi harga prediksi",
          value=original_price
      )
    except Exception as e:
      st.error(f'Terjadi kesalahan')
