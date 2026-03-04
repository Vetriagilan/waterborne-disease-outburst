import streamlit as st
import pandas as pd
import numpy as np
import pickle
import folium
from streamlit_folium import st_folium

st.set_page_config(layout="wide")
st.title("AI Water-Borne Disease Outbreak Prediction & Simulation System")

# ================= LOAD DATA =================
df = pd.read_csv("processed_dataset.csv")
df.columns = df.columns.str.strip()
df['date'] = pd.to_datetime(df['date'])

# Convert numeric columns
numeric_cols = [
    'Cases','preci','Temp',
    'synthetic_coliform_level',
    'synthetic_chlorine_residual',
    'synthetic_turbidity',
    'synthetic_sanitation_score',
    'synthetic_population_density',
    'Latitude','Longitude'
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=numeric_cols)
df = df.sort_values('date')

# ================= SIDEBAR SIMULATION =================
st.sidebar.header("Simulation Controls")

rain_factor = st.sidebar.slider("Rainfall multiplier", 0.5, 2.0, 1.0, 0.1)
temp_factor = st.sidebar.slider("Temperature multiplier", 0.5, 2.0, 1.0, 0.1)
water_factor = st.sidebar.slider("Water contamination multiplier", 0.5, 2.0, 1.0, 0.1)
sanitation_factor = st.sidebar.slider("Sanitation improvement factor", 0.5, 2.0, 1.0, 0.1)

# ================= APPLY SIMULATION (overwrite original columns) =================

df['preci'] = df['preci'] * rain_factor
df['Temp'] = df['Temp'] * temp_factor

df['synthetic_turbidity'] = df['synthetic_turbidity'] * water_factor
df['synthetic_coliform_level'] = df['synthetic_coliform_level'] * water_factor
df['synthetic_sanitation_score'] = df['synthetic_sanitation_score'] * sanitation_factor

# ================= FEATURE ENGINEERING =================
df['cases_last_week'] = df.groupby('district')['Cases'].shift(1)
df['cases_last_2weeks'] = df.groupby('district')['Cases'].shift(2)

df['rain_last_week'] = df.groupby('district')['preci'].shift(1)
df['temp_last_week'] = df.groupby('district')['Temp'].shift(1)

df['water_risk'] = (
    df['synthetic_turbidity'] *
    df['synthetic_coliform_level'] /
    (df['synthetic_chlorine_residual'] + 0.1)
)

df['weather_risk'] = df['preci'] * df['Temp']

df = df.dropna()

# ================= LOAD MODEL =================
model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))

features = [
    'cases_last_week','cases_last_2weeks',
    'rain_last_week','temp_last_week',
    'water_risk','weather_risk',
    'synthetic_sanitation_score',
    'synthetic_population_density'
]

# ================= FUTURE PREDICTION =================
latest = df.sort_values('date').groupby('district').tail(1)

X_future = latest[features]
X_future_scaled = scaler.transform(X_future)

latest['future_outbreak_probability'] = model.predict_proba(X_future_scaled)[:,1]

latest['future_risk_score'] = (
    0.5 * latest['future_outbreak_probability'] +
    0.2 * latest['water_risk']/latest['water_risk'].max() +
    0.2 * latest['weather_risk']/latest['weather_risk'].max() +
    0.1 * (1 - latest['synthetic_sanitation_score']/latest['synthetic_sanitation_score'].max())
)

# ================= ALERT PANEL =================
st.subheader("🚨 Predicted Outbreaks (Next 1–2 Weeks)")

alerts = latest[latest['future_outbreak_probability'] > 0.65]

if len(alerts)==0:
    st.success("No outbreaks predicted under current scenario")
else:
    st.error("⚠️ Potential outbreaks predicted")
    st.dataframe(alerts[['district','future_outbreak_probability','future_risk_score']])

# ================= HEATMAP =================
st.subheader("📍 Predicted Outbreak Map")

m = folium.Map(
    location=[latest['Latitude'].mean(), latest['Longitude'].mean()],
    zoom_start=8
)

for _, row in latest.iterrows():

    color="green"
    if row['future_risk_score']>0.7:
        color="red"
    elif row['future_risk_score']>0.4:
        color="orange"

    folium.CircleMarker(
        location=[row['Latitude'],row['Longitude']],
        radius=7,
        color=color,
        fill=True,
        fill_opacity=0.7,
        popup=f"{row['district']} | Risk {round(row['future_risk_score'],2)}"
    ).add_to(m)

st_folium(m, width=1200, height=500)

# ================= TREND PANEL =================
st.subheader("📈 District Case Trends")

district = st.selectbox("Select district", df['district'].unique())
sub = df[df['district']==district]

st.line_chart(sub.set_index('date')['Cases'])

# ================= DATA VIEW =================
with st.expander("View Simulation Data"):
    st.dataframe(latest)