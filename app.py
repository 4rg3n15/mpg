import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Predicción de consumo MPG", layout="centered")
modelo = joblib.load("best_mpg_model.joblib")  # pipeline: preprocesamiento + regresor

st.title("🚗 Predicción del consumo de combustible (mpg)")
st.write("Introduce las características del vehículo para estimar sus **millas por galón**.")

cylinders = st.selectbox("Número de cilindros", [3, 4, 5, 6, 8], index=1)
weight = st.number_input("Peso del vehículo (libras)", min_value=1500, max_value=5500, value=2800)
acceleration = st.slider("Aceleración 0-60 mph (s)", min_value=8.0, max_value=25.0, value=15.0, step=0.1)
origin = st.selectbox("Origen del vehículo", ["usa", "japan", "europe"])

if st.button("⚡ Predecir consumo"):
    entrada = pd.DataFrame([{"cylinders": cylinders, "weight": weight,
                             "acceleration": acceleration, "origin": origin}])
    mpg = float(modelo.predict(entrada)[0])

    st.markdown("---")
    col1, col2 = st.columns(2)
    col1.metric("Rendimiento estimado", f"{mpg:.1f} mpg")
    col2.metric("Equivalente", f"{mpg * 0.4251:.1f} km/L")
