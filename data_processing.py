import streamlit as st
import pandas as pd

st.set_page_config(page_title="Factory Production Dashboard", layout="wide")

st.title("Manufacturing Production Dashboard")
st.caption("Practice project: read production data from Excel with Pandas and Streamlit")

# Read Excel file
@st.cache_data
def load_data():
    data = pd.read_excel("manufacturing_production_sample.xlsx", sheet_name="Production")
    data["prod_date"] = pd.to_datetime(data["prod_date"])
    data["good_qty"] = data["actual_qty"] - data["ng_qty"]
    data["achievement_pct"] = data["actual_qty"] / data["plan_qty"] * 100
    data["defect_rate_pct"] = data["ng_qty"] / data["actual_qty"] * 100
    return data

df = load_data()

# Sidebar filters
st.sidebar.header("Filters")
selected_lines = st.sidebar.multiselect(
    "Select production line",
    options=sorted(df["line"].unique()),
    default=sorted(df["line"].unique())
)
selected_shifts = st.sidebar.multiselect(
    "Select shift",
    options=sorted(df["shift"].unique()),
    default=sorted(df["shift"].unique())
)

filtered = df[
    df["line"].isin(selected_lines) &
    df["shift"].isin(selected_shifts)
]

if filtered.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

# KPI calculations
total_plan = filtered["plan_qty"].sum()
total_actual = filtered["actual_qty"].sum()
total_good = filtered["good_qty"].sum()
total_ng = filtered["ng_qty"].sum()
achievement = total_actual / total_plan * 100 if total_plan else 0
defect_rate = total_ng / total_actual * 100 if total_actual else 0
total_downtime = filtered["downtime_min"].sum()

# KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Plan", f"{total_plan:,.0f}")
c2.metric("Total Actual", f"{total_actual:,.0f}")
c3.metric("Achievement", f"{achievement:.1f}%")
c4.metric("Good Quantity", f"{total_good:,.0f}")

c5, c6 = st.columns(2)
c5.metric("Defect Rate", f"{defect_rate:.2f}%")
c6.metric("Downtime", f"{total_downtime:,.0f} min")

# Charts
st.subheader("Actual Quantity by Production Line")
by_line = filtered.groupby("line", as_index=False)[["plan_qty", "actual_qty"]].sum()
st.bar_chart(by_line.set_index("line")[["plan_qty", "actual_qty"]])

st.subheader("Daily Production Trend")
by_date = filtered.groupby("prod_date", as_index=False)[["plan_qty", "actual_qty"]].sum()
st.line_chart(by_date.set_index("prod_date")[["plan_qty", "actual_qty"]])

st.subheader("Production Detail")
st.dataframe(filtered, use_container_width=True)

# Download filtered data
csv = filtered.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Download filtered data (CSV)",
    data=csv,
    file_name="filtered_production_data.csv",
    mime="text/csv"
)
