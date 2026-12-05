import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Cargar componentes pre-entrenados
encoder = joblib.load('encoder.joblib')
imputer = joblib.load('imputer.joblib')
scaler = joblib.load('scaler.joblib')
model = joblib.load('best_model.joblib')

st.set_page_config(page_title="Predicción MPG", layout="centered")

st.title("🚗 Clasificador de Rendimiento de Combustible (mpg)")
st.write("Introduce las características del automóvil para estimar si tendrá un **Alto Rendimiento**.")

# Entradas del usuario
cylinders = st.slider("Cilindros", min_value=3, max_value=8, value=4, step=1)
weight = st.number_input("Peso del Vehículo (libras)", min_value=1500, max_value=5500, value=2800)
acceleration = st.slider("Aceleración (0-60 mph en segs)", min_value=8.0, max_value=25.0, value=15.0, step=0.1)
model_year = st.slider("Año del Modelo (70-82)", min_value=70, max_value=82, value=76, step=1)
origin = st.selectbox("Origen del Vehículo", ["usa", "japan", "europe"])

if st.button("⚡ Analizar e Inferir Rendimiento"):
    # 1. Crear DataFrame con la estructura original
    input_data = pd.DataFrame([{
        'cylinders': cylinders,
        'weight': weight,
        'acceleration': acceleration,
        'model_year': model_year,
        'origin': origin
    }])

    # 2. Codificación One-Hot de 'origin'
    encoded_cols = encoder.transform(input_data[['origin']])
    encoded_names = encoder.get_feature_names_out(['origin'])
    encoded_df = pd.DataFrame(encoded_cols, columns=encoded_names, index=input_data.index)

    # Unir numéricas y categóricas codificadas
    num_cols = ['cylinders', 'weight', 'acceleration', 'model_year']
    input_prep = pd.concat([input_data[num_cols], encoded_df], axis=1)

    # 3. Imputación
    input_imputed = pd.DataFrame(imputer.transform(input_prep), columns=input_prep.columns)

    # 4. Escalado
    input_imputed[num_cols] = scaler.transform(input_imputed[num_cols])

    # 5. Predicción
    prediction = model.predict(input_imputed)[0]
    probability = model.predict_proba(input_imputed)[0][1]

    st.markdown("---精神")
    if prediction == 1:
        st.success("🎉 El vehículo está clasificado como **ALTO RENDIMIENTO**.")
    else:
        st.warning("⚠️ El vehículo está clasificado como **BAJO RENDIMIENTO**.")

    st.metric(label="Probabilidad de Alto Rendimiento", value=f"{probability * 100:.2f}%")
    st.progress(float(probability))
