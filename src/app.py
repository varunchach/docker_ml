# src/app.py
import streamlit as st
import joblib
import os
import numpy as np

MODEL_FILE = os.environ.get('MODEL_FILE', os.path.join('models', 'model.joblib'))

@st.cache_resource
def load_model(path):
    try:
        data = joblib.load(path)
        if isinstance(data, dict):
            return data.get('model'), data.get('target_names')
        return data, None
    except Exception:
        return None, None

model, target_names = load_model(MODEL_FILE)

st.set_page_config(page_title='Iris Classifier (Docker demo)', layout='centered')
st.title('Iris classifier — Docker for Data Science demo')

if model is None:
    st.error(f"Model not found at `{MODEL_FILE}`. Run `python src/train.py` to create it.")
    st.write('You can train the model locally then reload this app.')
else:
    st.markdown('Enter the four feature values below and click Predict.')
    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.number_input('Sepal length (cm)', min_value=0.0, max_value=10.0, value=5.1, step=0.1)
        sepal_width = st.number_input('Sepal width (cm)', min_value=0.0, max_value=10.0, value=3.5, step=0.1)
    with col2:
        petal_length = st.number_input('Petal length (cm)', min_value=0.0, max_value=10.0, value=1.4, step=0.1)
        petal_width = st.number_input('Petal width (cm)', min_value=0.0, max_value=10.0, value=0.2, step=0.1)

    if st.button('Predict'):
        features = np.array([sepal_length, sepal_width, petal_length, petal_width], dtype=float).reshape(1, -1)
        try:
            pred = model.predict(features)[0]
            probs = model.predict_proba(features)[0] if hasattr(model, 'predict_proba') else None
            label = target_names[int(pred)] if target_names is not None else str(int(pred))
            st.success(f'Prediction: {label} (class {int(pred)})')
            if probs is not None:
                prob_map = { (target_names[i] if target_names is not None else str(i)) : float(probs[i]) for i in range(len(probs)) }
                st.write('Class probabilities:')
                st.table(prob_map)
        except Exception as e:
            st.error(f'Prediction failed: {e}')

    with st.expander('About this demo'):
        st.write('This demo loads a pre-trained scikit-learn model from `models/model.joblib`.')
        st.write('To (re)train the model:')
        st.code('python src/train.py')