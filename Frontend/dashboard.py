import streamlit as st
import pandas as pd
import numpy as np
import os
import requests
import plotly.graph_objects as go
import pydeck as pdk

# ==================== CONFIGURATION ====================
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Traffic Forecasting System",
    page_icon="\U0001F6A6",
    layout="wide"
)

# ==================== API CLIENT ====================
def get_api(endpoint, params=None):
    try:
        response = requests.get(
            f"{API_BASE_URL}{endpoint}", params=params, timeout=60
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        st.error(f"API request failed: {exc}")
        st.stop()

# ==================== TRAFFIC CLASSIFICATION ====================
def traffic_status(speed):
    if speed >= 50:
        return "Free Flow"
    elif speed >= 30:
        return "Moderate Traffic"
    else:
        return "Slow Traffic"


def traffic_color(speed):
    if speed >= 50:
        return [34, 197, 94, 200]
    elif speed >= 30:
        return [245, 158, 11, 200]
    else:
        return [239, 68, 68, 200]

# ==================== HEADER ====================
st.title("\U0001F6A6 Traffic Forecasting System")
st.caption("DCRNN | METR-LA | Spatiotemporal Traffic Intelligence")
st.info("Historical replay demonstration. This application does not use live traffic data.")

# ==================== LOAD METADATA ====================
health = get_api("/health")
model_info = get_api("/model-info")
windows = get_api("/demo/windows")
sensor_data = get_api("/sensors")
sensors = pd.DataFrame(sensor_data["sensors"])

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("Forecast Controls")
    st.success("API Connected")
    st.write(f"Device: {health['device']}")
    st.write(f"Model: {model_info['model_name']}")
    window_id = st.selectbox("Historical window", windows["available_window_ids"])
    sensor_labels = dict(zip(sensors["sensor_index"], sensors["sensor_id"]))
    sensor_index = st.selectbox(
        "Traffic sensor", sensors["sensor_index"].tolist(),
        format_func=lambda index: f"Sensor {sensor_labels[index]} (Index {index})"
    )
    horizon = st.slider("Forecast horizon (minutes)", min_value=5, max_value=60, value=60, step=5)
    map_mode = st.radio("Map visualization", ["Current Speed", "Predicted Speed", "Actual Speed"])

# ==================== NETWORK PREDICTION ====================
network = get_api(f"/demo/network/{window_id}", params={"horizon": horizon // 5})
network_df = pd.DataFrame(network["sensors"])

# ==================== SELECTED SENSOR ====================
result = get_api(f"/demo/predict/{window_id}", params={"sensor_id": sensor_index})
historical = np.asarray(result["historical_speeds"])
predicted = np.asarray(result["predicted_speeds"])
actual = np.asarray(result["actual_speeds"])
current_speed = historical[-1]
forecast_speed = predicted[horizon // 5 - 1]
speed_change = forecast_speed - current_speed

# ==================== KPI METRICS ====================
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current Speed", f"{current_speed:.2f} mph")
col2.metric(f"+{horizon} min Forecast", f"{forecast_speed:.2f} mph", delta=f"{speed_change:.2f} mph")
col3.metric("Forecast MAE (12 steps)", f"{result['metrics']['mae']:.2f} mph")
col4.metric("Forecast RMSE (12 steps)", f"{result['metrics']['rmse']:.2f} mph")
st.divider()

# ==================== GEOGRAPHICAL MAP ====================
st.subheader("Traffic Sensor Network")
speed_columns = {
    "Current Speed": "current_speed",
    "Predicted Speed": "predicted_speed",
    "Actual Speed": "actual_speed"
}
selected_column = speed_columns[map_mode]
network_df["display_speed"] = network_df[selected_column]
network_df["traffic_status"] = network_df["display_speed"].apply(traffic_status)
network_df["color"] = network_df["display_speed"].apply(traffic_color)
network_df["display_speed"] = network_df["display_speed"].round(2)
network_df["predicted_speed"] = network_df["predicted_speed"].round(2)

layer = pdk.Layer(
    "ScatterplotLayer", data=network_df,
    get_position="[longitude, latitude]", get_fill_color="color",
    get_radius=180, radius_min_pixels=4, radius_max_pixels=15,
    pickable=True, auto_highlight=True
)
selected_sensor = network_df[network_df["sensor_index"] == sensor_index]
selected_layer = pdk.Layer(
    "ScatterplotLayer", data=selected_sensor,
    get_position="[longitude, latitude]", get_fill_color=[0, 0, 0, 0],
    get_line_color=[0, 120, 255, 255], get_radius=350,
    stroked=True, line_width_min_pixels=3, pickable=False
)
view_state = pdk.ViewState(
    latitude=float(network_df["latitude"].mean()),
    longitude=float(network_df["longitude"].mean()), zoom=9, pitch=0
)
tooltip = {"text": (
    "Sensor: {sensor_id}\n"
    "Speed: {display_speed} mph\n"
    "Status: {traffic_status}\n"
    "Forecast: {predicted_speed} mph"
)}
deck = pdk.Deck(
    layers=[layer, selected_layer], initial_view_state=view_state,
    map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    tooltip=tooltip
)
st.pydeck_chart(deck)
st.caption(
    "\U0001F7E2 Free flow: \u226550 mph | "
    "\U0001F7E0 Moderate: 30 to <50 mph | "
    "\U0001F534 Slow: below 30 mph | "
    "\U0001F535 Ring: selected sensor"
)

# ==================== FORECAST CHART ====================
st.subheader(f"Traffic Forecast Sensor {sensor_labels[sensor_index]}")
historical_minutes = result["historical_minutes"]
forecast_minutes = result["forecast_minutes"]
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=historical_minutes, y=historical, mode="lines+markers",
    name="Historical Speed", line=dict(color="#94A3B8", width=3)
))
fig.add_trace(go.Scatter(
    x=[0] + forecast_minutes, y=[current_speed] + predicted.tolist(),
    mode="lines+markers", name="Predicted Speed", line=dict(color="#2563EB", width=3)
))
fig.add_trace(go.Scatter(
    x=[0] + forecast_minutes, y=[current_speed] + actual.tolist(),
    mode="lines+markers", name="Actual Speed",
    line=dict(color="#16A34A", width=2, dash="dash")
))
fig.add_vline(x=0, line_dash="dot", annotation_text="Forecast origin")
fig.add_vrect(x0=0, x1=60, fillcolor="royalblue", opacity=0.06, line_width=0)
fig.update_layout(
    xaxis_title="Relative Time (minutes)", yaxis_title="Traffic Speed (mph)",
    hovermode="x unified", height=450, legend=dict(orientation="h", y=1.12)
)
st.plotly_chart(fig, use_container_width=True)

# ==================== HORIZON-WISE RESULTS ====================
st.subheader("Horizon-wise Prediction Results")
forecast_table = pd.DataFrame({
    "Forecast (minutes)": forecast_minutes,
    "Predicted (mph)": predicted,
    "Actual (mph)": actual,
    "Absolute Error": np.abs(actual - predicted)
})
st.dataframe(forecast_table.round(2), use_container_width=True, hide_index=True)

# ==================== NETWORK OVERVIEW ====================
st.subheader("Network Traffic Overview")
counts = network_df["traffic_status"].value_counts()
col1, col2, col3 = st.columns(3)
col1.metric("Free Flow Sensors", int(counts.get("Free Flow", 0)))
col2.metric("Moderate Traffic Sensors", int(counts.get("Moderate Traffic", 0)))
col3.metric("Slow Traffic Sensors", int(counts.get("Slow Traffic", 0)))

# ==================== SYSTEM PERFORMANCE ====================
st.divider()
st.subheader("System Performance")
stats = get_api("/cache/stats")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Cache Status", "HIT" if network["cache_hit"] else "MISS")
col2.metric("Prediction Processing", f"{network['prediction_processing_ms']:.4f} ms")
col3.metric("Cached Windows", stats["cached_windows"])
col4.metric("Cache Hit Rate", f"{stats['hit_rate']:.2f}%")
with st.expander("Detailed Cache Statistics"):
    st.json(stats)
st.caption(
    "DCRNN \u2022 207 sensors \u2022 12 historical steps "
    "\u2022 12 forecast steps \u2022 FastAPI \u2022 PyTorch"
)
