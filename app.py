import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

# --- 1. Cache the Models ---
@st.cache_resource
def load_models():
    """Loads all trained models, scaler, and encoder from .pkl files."""
    try:
        with open('decision_tree_model.pkl', 'rb') as f:
            dt = pickle.load(f)

        with open('knn_model.pkl', 'rb') as f:
            knn = pickle.load(f)

        with open('kmeans_model.pkl', 'rb') as f:
            kmeans = pickle.load(f)

        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)

        with open('label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)

        return dt, knn, kmeans, scaler, le

    except FileNotFoundError:
        st.error("Model files not found! Ensure all .pkl files are in the same folder as app.py")
        return None


# --- 2. Load Models ---
models = load_models()

# --- 3. Page Setup ---
st.set_page_config(page_title="Crop Recommendation System", page_icon="🌾")
st.title("🌾 Crop Recommendation System")
st.markdown("Enter your farm's conditions to find the best crop recommendation.")

if models:
    dt, knn, kmeans, scaler, le = models

    # --- 4. Sidebar Inputs ---
    st.sidebar.header("Enter Farm Conditions")
    N = st.sidebar.slider("Nitrogen (N) (kg/ha)", 0, 140, 90)
    P = st.sidebar.slider("Phosphorus (P) (kg/ha)", 5, 145, 42)
    K = st.sidebar.slider("Potassium (K) (kg/ha)", 5, 205, 43)
    temperature = st.sidebar.slider("Temperature (°C)", 8.0, 44.0, 20.87)
    humidity = st.sidebar.slider("Humidity (%)", 14.0, 100.0, 82.0)
    ph = st.sidebar.slider("Soil pH", 3.5, 9.9, 6.5)
    rainfall = st.sidebar.slider("Rainfall (mm)", 20.0, 300.0, 202.9)

    model_choice = st.sidebar.radio(
        "Choose a Prediction Model:",
        ('Decision Tree (Highest Accuracy)', 'K-Nearest Neighbors (KNN)')
    )

    # --- 5. Prepare Input Data ---
    input_data = pd.DataFrame({
        'N': [N],
        'P': [P],
        'K': [K],
        'temperature': [temperature],
        'humidity': [humidity],
        'ph': [ph],
        'rainfall': [rainfall]
    })

    input_data_scaled = scaler.transform(input_data)

    st.header("Your Input Parameters")
    st.dataframe(input_data)

    # --- 6. Prediction Logic ---
    if st.button("Predict Recommended Crop"):
        prediction_num = None

        if 'Decision Tree' in model_choice:
            prediction_num = dt.predict(input_data)[0]
        else:
            prediction_num = knn.predict(input_data_scaled)[0]

        # --- Safe Label Handling ---
        try:
            # If model output is numeric, decode; else, just use directly
            if isinstance(prediction_num, (int, float, np.integer)):
                crop_name = le.inverse_transform([prediction_num])[0]
            else:
                crop_name = str(prediction_num)
        except Exception as e:
            st.warning(f"Label decoding failed: {e}")
            crop_name = str(prediction_num)

        # --- Display Results ---
        st.balloons()
        st.success(f"🌱 Recommended Crop: **{crop_name.title()}**")
        st.info(f"Prediction made using {model_choice}.")

        # --- 📊 Graph Section ---
        st.subheader("📊 Farm Condition Analysis")

        # 1️⃣ Bar Chart (Input Features)
        fig_bar = px.bar(
            input_data.melt(var_name="Parameter", value_name="Value"),
            x="Parameter",
            y="Value",
            title=f"Farm Condition Levels for Predicted Crop: {crop_name.title()}",
            color="Parameter",
            text="Value"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # 2️⃣ Pie Chart (NPK Ratio)
        st.subheader("🍰 Soil Nutrient Ratio (N:P:K)")
        npk_data = pd.DataFrame({
            'Nutrient': ['Nitrogen', 'Phosphorus', 'Potassium'],
            'Amount': [N, P, K]
        })
        fig_pie = px.pie(
            npk_data,
            names='Nutrient',
            values='Amount',
            title="Soil Nutrient Composition (N:P:K)",
            hole=0.3
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        # 3️⃣ Radar Chart (Spider View)
        st.subheader("🌐 Farm Profile Radar View")
        categories = list(input_data.columns)
        values = input_data.iloc[0].tolist()
        values += values[:1]  # close the loop

        fig_radar = go.Figure(
            data=[
                go.Scatterpolar(
                    r=values,
                    theta=categories + [categories[0]],
                    fill='toself',
                    name='Your Farm'
                )
            ]
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True)),
            showlegend=True
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # 4️⃣ Cluster Visualization (if available)
        st.subheader("🧭 Cluster Visualization (K-Means)")
        try:
            cluster_centers = pd.DataFrame(kmeans.cluster_centers_, columns=input_data.columns)
            user_scaled = pd.DataFrame(input_data_scaled, columns=input_data.columns)

            fig_cluster = px.scatter(
                cluster_centers,
                x='N', y='P',
                title="Cluster Centers Visualization (N vs P)",
                color=cluster_centers.index.astype(str),
                labels={'color': 'Cluster'}
            )
            fig_cluster.add_trace(
                go.Scatter(
                    x=user_scaled['N'], y=user_scaled['P'],
                    mode='markers+text',
                    text=[f"Your Farm ({crop_name.title()})"],
                    textposition='top center',
                    marker=dict(size=15, color='black', symbol='star')
                )
            )
            st.plotly_chart(fig_cluster, use_container_width=True)
        except Exception as e:
            st.warning(f"Cluster visualization not available: {e}")

    # --- 7. Cluster Info ---
    st.header("🔬 Cluster Analysis")
    try:
        cluster_prediction = kmeans.predict(input_data_scaled)[0]
        st.info(f"Your farm conditions belong to **Cluster {cluster_prediction}**.")
    except Exception:
        st.warning("K-Means clustering not available or model not compatible.")

else:
    st.warning("Models not loaded. Please check .pkl files.")
