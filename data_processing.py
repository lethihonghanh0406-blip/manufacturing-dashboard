
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Air Compressor 05 - Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Air Compressor 05")
st.subheader("Predictive Maintenance & Vibration Analytics")

st.caption(
    "Operating Trends | Load Normalization | "
    "Anomaly Detection | Maintenance Insights"
)

# =====================================================
# 2. DATA INPUT
# =====================================================

uploaded_file = st.sidebar.file_uploader(
    "Upload Compressor CSV",
    type=["csv"]
)

if uploaded_file is not None:
    raw = pd.read_csv(uploaded_file)
else:
    # Resolve the default file relative to this script, not the
    # current working directory, so the app works from any folder.
    DEFAULT_CSV = (
        Path(__file__).resolve().parent
        / "fum_predictive_maintenance_2026-11-19 - AirCompressor05.csv"
    )
    try:
        raw = pd.read_csv(DEFAULT_CSV)
    except FileNotFoundError:
        st.info("Please upload your Air Compressor CSV file.")
        st.stop()

required = {"DateTime", "TagName", "Value"}

if not required.issubset(raw.columns):
    st.error("CSV must contain DateTime, TagName and Value.")
    st.stop()

raw["DateTime"] = pd.to_datetime(
    raw["DateTime"], errors="coerce"
)
raw["Value"] = pd.to_numeric(
    raw["Value"], errors="coerce"
)

raw = raw.dropna(
    subset=["DateTime", "TagName", "Value"]
)

# =====================================================
# 3. TRANSFORM LONG DATA TO WIDE DATA
# =====================================================

data = raw.pivot_table(
    index="DateTime",
    columns="TagName",
    values="Value",
    aggfunc="mean"
).sort_index()

def get_tag(pattern):
    matches = [
        c for c in data.columns
        if pattern in c
    ]

    if not matches:
        return None

    return data[matches[0]]

wide = pd.DataFrame(index=data.index)

# Operating parameters
tag_mapping = {
    "Motor_Speed": "PARAM_MOTOR_SPEED",
    "Package_kW": "PARAM_PACKAGE_KW",
    "Capacity": "PARAM_PERCENT_CAPACITY"
}

for name, pattern in tag_mapping.items():
    wide[name] = get_tag(pattern)

# Vibration sensors
sensors = ["SE01", "SE02", "SE03", "SE04", "SE05"]

for sensor in sensors:

    patterns = {
        "RMS_Time": f"{sensor}_a_RMS_Time",
        "RMS_Freq": f"{sensor}_a_RMS_Freq",
        "Velocity_RMS": f"{sensor}_v_RMS_Freq",
        "Peak_Time": f"{sensor}_a_Peak_Time"
    }

    for metric, pattern in patterns.items():
        wide[f"{sensor}_{metric}"] = get_tag(pattern)

wide = wide.replace([np.inf, -np.inf], np.nan)

required_columns = [
    "Motor_Speed", "Package_kW", "Capacity"
] + [f"{s}_RMS_Time" for s in sensors]

wide = wide.dropna(subset=required_columns)

if len(wide) < 30:
    st.error("Insufficient complete observations for analysis.")
    st.stop()

# =====================================================
# 4. SIDEBAR CONFIGURATION
# =====================================================

st.sidebar.header("Model Settings")

false_alarm_quantile = st.sidebar.slider(
    "Anomaly threshold percentile",
    min_value=95.0,
    max_value=99.9,
    value=99.0,
    step=0.1
)

persistence = st.sidebar.checkbox(
    "Require 2 consecutive anomalous observations",
    value=True
)

st.sidebar.divider()

# Peak_Time must be confirmed as peak amplitude
crest_confirmed = st.sidebar.checkbox(
    "I confirm Peak_Time is peak amplitude, "
    "in the same units and measurement window as RMS_Time",
    value=False
)

# =====================================================
# 5. DATA QUALITY & KPI
# =====================================================

st.header("1. Operating Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Data Points",
    f"{len(wide):,}"
)

c2.metric(
    "Motor Speed",
    f"{wide['Motor_Speed'].mean():,.0f}"
)

c3.metric(
    "Package Power",
    f"{wide['Package_kW'].mean():.1f} kW"
)

c4.metric(
    "Average Capacity",
    f"{wide['Capacity'].mean():.1f}%"
)

st.caption(
    f"Period: {wide.index.min()} to {wide.index.max()} "
    f"| Sampling interval: approximately "
    f"{wide.index.to_series().diff().median()}"
)

# =====================================================
# 6. OPERATING TRENDS
# =====================================================

st.header("2. Operating Trends")

operating = wide.reset_index()

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=operating["DateTime"],
    y=operating["Motor_Speed"],
    name="Motor Speed",
    mode="lines",
    yaxis="y"
))

fig.add_trace(go.Scatter(
    x=operating["DateTime"],
    y=operating["Capacity"],
    name="Capacity (%)",
    mode="lines",
    yaxis="y2"
))

def padded_range(series, pad=0.08):
    # Add headroom/footroom so peaks are not clipped at the plot edge
    lo, hi = series.min(), series.max()
    span = (hi - lo) if hi > lo else abs(hi) or 1.0
    return [lo - pad * span, hi + pad * span]

fig.update_layout(
    title="Motor Speed & Capacity Over Time",
    xaxis_title="Timestamp",
    yaxis=dict(
        title="Motor Speed (RPM)",
        range=padded_range(operating["Motor_Speed"])
    ),
    yaxis2=dict(
        title="Capacity (%)",
        overlaying="y",
        side="right",
        range=padded_range(operating["Capacity"])
    ),
    hovermode="x unified",
    template="plotly_white",
    height=400,
    margin=dict(t=60)
)

st.plotly_chart(fig, width="stretch")

# =====================================================
# 7. VIBRATION TRENDS
# =====================================================

st.header("3. Vibration Analysis")

rms_columns = [
    f"{s}_RMS_Time" for s in sensors
]

vibration = wide.reset_index()[
    ["DateTime"] + rms_columns
].melt(
    id_vars="DateTime",
    var_name="Sensor",
    value_name="Vibration_RMS"
)

vibration["Sensor"] = vibration["Sensor"].str.replace(
    "_RMS_Time", "", regex=False
)

fig = px.line(
    vibration,
    x="DateTime",
    y="Vibration_RMS",
    color="Sensor",
    title="Vibration RMS Trend - SE01 to SE05",
    labels={
        "DateTime": "Timestamp",
        "Vibration_RMS": "RMS Time",
        "Sensor": "Sensor Cluster"
    }
)

fig.update_layout(
    hovermode="x unified",
    template="plotly_white",
    height=480
)

st.plotly_chart(fig, width="stretch")

# Focus on SE03 and SE04
focus = wide.reset_index()[
    ["DateTime", "SE03_RMS_Time", "SE04_RMS_Time"]
].melt(
    id_vars="DateTime",
    var_name="Sensor",
    value_name="RMS"
)

fig = px.line(
    focus,
    x="DateTime",
    y="RMS",
    color="Sensor",
    title="Priority Monitoring - SE03 & SE04"
)

fig.update_layout(
    hovermode="x unified",
    template="plotly_white"
)

st.plotly_chart(fig, width="stretch")

# =====================================================
# 8. LOAD NORMALIZATION
# =====================================================

st.header("4. Load-Normalized Vibration")

# Ridge regression estimates expected RMS
# under the observed operating conditions.

operating_features = [
    "Motor_Speed",
    "Package_kW",
    "Capacity"
]

X = wide[operating_features].copy()

# Remove constant or invalid columns
X = X.loc[:, X.nunique() > 1]

residual_columns = []

for sensor in sensors:

    target = wide[f"{sensor}_RMS_Time"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regression", Ridge(alpha=10.0))
    ])

    model.fit(X, target)

    expected = model.predict(X)

    wide[f"{sensor}_Expected_RMS"] = expected

    wide[f"{sensor}_Residual"] = (
        target - expected
    )

    # Robust Z-score using median and MAD
    residual = wide[f"{sensor}_Residual"]

    median = residual.median()
    mad = np.median(
        np.abs(residual - median)
    )

    if mad > 1e-9:
        robust_z = (
            residual - median
        ) / (1.4826 * mad)
    else:
        std = residual.std()
        robust_z = (
            residual - median
        ) / std if std > 1e-9 else residual * 0

    wide[f"{sensor}_Residual_Z"] = robust_z

    residual_columns.append(
        f"{sensor}_Residual_Z"
    )

st.markdown(
    """
    **Interpretation**

    - Positive residual: vibration is higher than expected.
    - Negative residual: vibration is lower than expected.
    - Residual near zero: vibration is consistent with the
      estimated operating baseline.
    """
)

normalized = wide.reset_index().melt(
    id_vars="DateTime",
    value_vars=residual_columns,
    var_name="Sensor",
    value_name="Normalized_Vibration"
)

normalized["Sensor"] = normalized["Sensor"].str.replace(
    "_Residual_Z", "", regex=False
)

fig = px.line(
    normalized,
    x="DateTime",
    y="Normalized_Vibration",
    color="Sensor",
    title="Load-Normalized Vibration Residuals",
    labels={
        "Normalized_Vibration": "Robust Residual Z-score"
    }
)

fig.add_hline(
    y=0,
    line_dash="dash",
    annotation_text="Expected baseline"
)

fig.update_layout(
    hovermode="x unified",
    template="plotly_white",
    height=450
)

st.plotly_chart(fig, width="stretch")

# Priority sensors: residual Z separates load-driven
# variation (near 0) from abnormal vibration (|Z| >= 3).
fig = px.line(
    normalized[normalized["Sensor"].isin(["SE03", "SE04"])],
    x="DateTime",
    y="Normalized_Vibration",
    color="Sensor",
    title="Priority Monitoring - SE03 & SE04 (load-normalized)",
    labels={"Normalized_Vibration": "Robust Residual Z-score"}
)

fig.add_hline(y=3, line_dash="dot", annotation_text="+3 abnormal")
fig.add_hline(y=-3, line_dash="dot", annotation_text="-3 abnormal")

fig.update_layout(
    hovermode="x unified",
    template="plotly_white",
    height=400
)

st.plotly_chart(fig, width="stretch")

# =====================================================
# 9. CREST FACTOR
# =====================================================

st.header("5. Mechanical Impact Indicator")

if crest_confirmed:

    for sensor in sensors:

        peak = wide[f"{sensor}_Peak_Time"]
        rms = wide[f"{sensor}_RMS_Time"]

        wide[f"{sensor}_Crest_Factor"] = (
            peak.abs() / rms.abs().replace(0, np.nan)
        )

    cf_columns = [
        f"{s}_Crest_Factor" for s in sensors
    ]

    cf_data = wide.reset_index().melt(
        id_vars="DateTime",
        value_vars=cf_columns,
        var_name="Sensor",
        value_name="Crest_Factor"
    )

    cf_data["Sensor"] = cf_data["Sensor"].str.replace(
        "_Crest_Factor", "", regex=False
    )

    fig = px.line(
        cf_data,
        x="DateTime",
        y="Crest_Factor",
        color="Sensor",
        title="Crest Factor Trend"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

else:

    st.warning(
        "Crest Factor is not calculated. "
        "Please verify that Peak_Time represents peak amplitude "
        "in the same units and measurement window as RMS_Time. "
        "Do not treat an arbitrary peak-time field as peak amplitude."
    )

# =====================================================
# 10. ANOMALY DETECTION
# =====================================================

st.header("6. Machine Learning - Anomaly Detection")

# Feature matrix: load-normalized residuals
# plus vibration frequency indicators.

model_features = residual_columns.copy()

for sensor in sensors:

    for metric in ["RMS_Freq", "Velocity_RMS"]:

        col = f"{sensor}_{metric}"

        if col in wide.columns and wide[col].notna().any():

            values = wide[col]

            median = values.median()
            mad = np.median(
                np.abs(values - median)
            )

            if mad > 1e-9:
                wide[f"{col}_Z"] = (
                    values - median
                ) / (1.4826 * mad)
            else:
                wide[f"{col}_Z"] = 0.0

            model_features.append(
                f"{col}_Z"
            )

feature_data = (
    wide[model_features]
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)

# Isolation Forest
anomaly_model = IsolationForest(
    n_estimators=300,
    contamination="auto",
    random_state=42
)

anomaly_model.fit(feature_data)

raw_score = -anomaly_model.decision_function(
    feature_data
)

# Convert anomaly score to 0-100 empirical percentile
risk_score = (
    pd.Series(raw_score, index=wide.index)
    .rank(pct=True) * 100
)

wide["Anomaly_Score"] = risk_score

# Dynamic threshold
threshold = np.quantile(
    risk_score,
    false_alarm_quantile / 100
)

wide["Raw_Flag"] = (
    wide["Anomaly_Score"] >= threshold
).astype(int)

# Reduce isolated alerts by requiring persistence
if persistence:

    previous_flag = wide["Raw_Flag"].shift(1)

    wide["Anomaly_Flag"] = (
        (wide["Raw_Flag"] == 1) &
        (previous_flag == 1)
    ).astype(int)

else:

    wide["Anomaly_Flag"] = wide["Raw_Flag"]

# =====================================================
# 11. TOP CONTRIBUTING SENSORS
# =====================================================

def get_top_sensor(row):

    scores = {
        sensor: abs(row[f"{sensor}_Residual_Z"])
        for sensor in sensors
    }

    return max(scores, key=scores.get)

wide["Top_Sensor"] = wide.apply(
    get_top_sensor,
    axis=1
)

def get_sensor_contributions(row):

    scores = {
        sensor: abs(row[f"{sensor}_Residual_Z"])
        for sensor in sensors
    }

    ordered = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ", ".join(
        [f"{sensor} ({score:.2f})"
         for sensor, score in ordered[:3]]
    )

wide["Top_Contributors"] = wide.apply(
    get_sensor_contributions,
    axis=1
)

# =====================================================
# 12. MAINTENANCE HYPOTHESIS
# =====================================================

def maintenance_hypothesis(row):

    if row["Anomaly_Flag"] == 0:
        return "Normal / Continue Monitoring"

    z_values = {
        s: abs(row[f"{s}_Residual_Z"])
        for s in sensors
    }

    active = [
        s for s, value in z_values.items()
        if value >= 3
    ]

    # Abrupt operating transition
    speed_change = abs(
        row["Motor_Speed"]
        - previous_speed.loc[row.name]
    )

    capacity_change = abs(
        row["Capacity"]
        - previous_capacity.loc[row.name]
    )

    # Impact-related indication, only if verified
    if crest_confirmed:

        cf = [
            row[f"{s}_Crest_Factor"]
            for s in sensors
        ]

        cf_median = np.nanmedian(cf)

        if cf_median > 0 and len(active) >= 1:
            return "Possible impact / bearing inspection"

    if (speed_change > speed_step_threshold or
            capacity_change > capacity_step_threshold):
        return "Operating transition / Unloader valve inspection"

    if len(active) >= 3:
        return "Rotor / Dynamic imbalance inspection"

    if "SE03" in active or "SE04" in active:
        return "Localized vibration / Bearing inspection"

    return "Mechanical source unidentified - Inspect"

previous_speed = wide["Motor_Speed"].shift(1).fillna(
    wide["Motor_Speed"]
)

previous_capacity = wide["Capacity"].shift(1).fillna(
    wide["Capacity"]
)

# Data-driven operating-transition thresholds (replace fixed
# 150 RPM / 10 % limits): flag the largest 5 % of sample-to-sample steps.
speed_step_threshold = (
    wide["Motor_Speed"].diff().abs().quantile(0.95)
)
capacity_step_threshold = (
    wide["Capacity"].diff().abs().quantile(0.95)
)

wide["Suspected_Component"] = wide.apply(
    maintenance_hypothesis,
    axis=1
)

# =====================================================
# 13. ALERT SUMMARY
# =====================================================

st.header("7. Predictive Maintenance Alerts")

alerts = wide[wide["Anomaly_Flag"] == 1].copy()

c1, c2, c3 = st.columns(3)

c1.metric(
    "Detected Alerts",
    len(alerts)
)

c2.metric(
    "Highest Risk Score",
    f"{wide['Anomaly_Score'].max():.1f}"
)

c3.metric(
    "Anomaly Threshold",
    f"{threshold:.1f}"
)

# Anomaly score over time
fig = px.line(
    wide.reset_index(),
    x="DateTime",
    y="Anomaly_Score",
    title="Anomaly Risk Score Over Time"
)

fig.add_hline(
    y=threshold,
    line_dash="dash",
    annotation_text="Risk threshold"
)

# Fixed size and y-range: the chart keeps the same layout on hover
# and the top of the score (100) and threshold are not clipped.
fig.update_layout(
    height=400,
    margin=dict(t=60, b=40, l=60, r=40),
    yaxis=dict(range=[0, 105], title="Anomaly Score (0-100)"),
    hovermode="x unified",
    template="plotly_white"
)

st.plotly_chart(
    fig,
    width="stretch",
    config={"displaylogo": False}
)

# =====================================================
# 14. ALERT TABLE
# =====================================================

st.subheader("Time-Series Alert Table")

alert_table = wide.reset_index()[
    [
        "DateTime",
        "Motor_Speed",
        "Package_kW",
        "Capacity",
        "Anomaly_Score",
        "Anomaly_Flag",
        "Top_Sensor",
        "Top_Contributors",
        "Suspected_Component"
    ]
].copy()

alert_table = alert_table.sort_values("DateTime")

st.dataframe(
    alert_table,
    width="stretch",
    hide_index=True
)

# Download all time-series predictions
csv_output = alert_table.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    "Download Prediction Results CSV",
    data=csv_output,
    file_name="AirCompressor05_Predictive_Maintenance.csv",
    mime="text/csv"
)

# =====================================================
# 15. MAINTENANCE TIMELINE
# =====================================================

st.header("8. Maintenance Planning")

if len(alerts) > 0:

    maintenance_table = alerts.reset_index()[
        [
            "DateTime",
            "Anomaly_Score",
            "Top_Sensor",
            "Top_Contributors",
            "Suspected_Component"
        ]
    ].sort_values(
        "DateTime"
    )

    st.dataframe(
        maintenance_table,
        width="stretch",
        hide_index=True
    )

else:

    st.success(
        "No persistent anomalies detected "
        "under the current model settings."
    )

st.caption(
    "Predictive indicators are investigation aids, not confirmed "
    "failure diagnoses. Validate alerts with maintenance inspections."
)
