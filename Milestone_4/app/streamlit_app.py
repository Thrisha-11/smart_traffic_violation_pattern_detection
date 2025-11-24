import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from PIL import Image

from yolo_utils import detect_on_image, classify_density  # YOLO helper

# ================== PAGE CONFIG + SMALL CSS ==================

st.set_page_config(
    page_title="Smart Traffic Violation Pattern Dashboard",
    layout="wide"
)

st.markdown(
    """
    <style>
    .main {
        background-color: #0f172a10;
    }
    .metric-card {
        padding: 1rem;
        border-radius: 0.75rem;
        background-color: #0f172a;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

DATA_PATH = "data/traffic_violations.csv"


# ================== DATA LOADING ==================

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # EXPECTED COLUMNS (if different in your CSV, adjust here):
    # Violation_ID, Timestamp, Location, Violation_Type, Vehicle_Type, Severity

    df["ParsedTS"] = pd.to_datetime(
        df["Timestamp"],
        errors="coerce",
        infer_datetime_format=True,
        dayfirst=True
    )
    df = df.dropna(subset=["ParsedTS"])

    df["date"] = df["ParsedTS"].dt.date
    df["hour"] = df["ParsedTS"].dt.hour
    df["day_of_week"] = df["ParsedTS"].dt.day_name()
    df["month"] = df["ParsedTS"].dt.month
    df["year"] = df["ParsedTS"].dt.year
    df["time_window"] = (df["hour"] // 3) * 3
    df["week_type"] = df["ParsedTS"].dt.dayofweek.map(
        lambda x: "Weekend" if x >= 5 else "Weekday"
    )

    return df


if not os.path.exists(DATA_PATH):
    st.error(
        f"❌ Data file not found at `{DATA_PATH}`.\n\n"
        "Copy `traffic_violations.csv` into the `data/` folder."
    )
    st.stop()

df = load_data(DATA_PATH)

# ================== SIDEBAR FILTERS ==================

st.sidebar.title("🔍 Filters")

min_date = df["date"].min()
max_date = df["date"].max()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, tuple):
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

filtered = df[(df["date"] >= start_date) & (df["date"] <= end_date)]

# Violation type filter
if "Violation_Type" in filtered.columns:
    all_types = sorted(filtered["Violation_Type"].dropna().unique())
    selected_types = st.sidebar.multiselect(
        "Violation Type",
        options=all_types,
        default=all_types
    )
    if selected_types:
        filtered = filtered[filtered["Violation_Type"].isin(selected_types)]
else:
    selected_types = []

# Severity filter
if "Severity" in filtered.columns:
    all_severity = sorted(filtered["Severity"].dropna().unique())
    selected_severity = st.sidebar.multiselect(
        "Severity",
        options=all_severity,
        default=all_severity
    )
    if selected_severity:
        filtered = filtered[filtered["Severity"].isin(selected_severity)]
else:
    selected_severity = []

st.sidebar.markdown(f"**Rows after filter:** {len(filtered)}")

# ================== HEADER ==================

st.title("🚦 Smart Traffic Violation Pattern Detector")

st.markdown(
    """
This interactive dashboard belongs to **Milestone 4: Reporting, Visualization & System Refinement**.

It supports:
- Time-based violation analysis  
- Violation type distributions  
- High-risk location hotspots  
- **YOLO-based media input (photo/video) for live traffic context**  
- Exportable CSV/JSON reports  
"""
)

# ---- Tabs ----
tab_overview, tab_time, tab_type, tab_hotspots, tab_media, tab_export = st.tabs(
    ["📌 Overview", "⏱ Time Analysis", "🚗 Violation Types",
     "📍 Hotspots", "📷 Media Analysis", "📤 Exports"]
)

# ================== OVERVIEW TAB ==================

with tab_overview:
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Violations", len(filtered))
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Unique Locations", filtered["Location"].nunique())
        st.markdown("</div>", unsafe_allow_html=True)

    with c3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        n_types = filtered["Violation_Type"].nunique() if "Violation_Type" in filtered.columns else 0
        st.metric("Violation Types", n_types)
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Daily Violation Trend")

    daily = (
        filtered.groupby("date")["Violation_ID"]
        .count()
        .reset_index()
        .rename(columns={"Violation_ID": "total_violations"})
    )

    if not daily.empty:
        fig_daily = px.line(
            daily, x="date", y="total_violations",
            markers=True, title="Violations per Day"
        )
        st.plotly_chart(fig_daily, use_container_width=True)
    else:
        st.info("No data for selected filters.")

# ================== TIME ANALYSIS TAB ==================

with tab_time:
    colA, colB = st.columns(2)

    with colA:
        st.subheader("By Hour of Day")
        hour_counts = (
            filtered.groupby("hour")["Violation_ID"]
            .count()
            .reset_index()
            .rename(columns={"Violation_ID": "total_violations"})
        )
        if not hour_counts.empty:
            fig_hour = px.bar(
                hour_counts, x="hour", y="total_violations",
                title="Violations per Hour"
            )
            st.plotly_chart(fig_hour, use_container_width=True)
        else:
            st.info("No hour-level data for current filters.")

    with colB:
        st.subheader("Day vs Hour Heatmap")
        heat = (
            filtered.groupby(["day_of_week", "hour"])["Violation_ID"]
            .count()
            .reset_index()
            .rename(columns={"Violation_ID": "count"})
        )
        if not heat.empty:
            fig_heat = px.density_heatmap(
                heat,
                x="hour",
                y="day_of_week",
                z="count",
                color_continuous_scale="Blues",
                title="Violation Density by Day & Hour"
            )
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("No data to build heatmap.")

    st.subheader("Weekday vs Weekend (by Violation Type)")
    if "Violation_Type" in filtered.columns:
        week_counts = (
            filtered.groupby(["week_type", "Violation_Type"])["Violation_ID"]
            .count()
            .reset_index()
            .rename(columns={"Violation_ID": "count"})
        )
        if not week_counts.empty:
            fig_week = px.bar(
                week_counts,
                x="Violation_Type",
                y="count",
                color="week_type",
                barmode="group",
                title="Weekday vs Weekend Violations"
            )
            st.plotly_chart(fig_week, use_container_width=True)
        else:
            st.info("No data for weekday/weekend comparison.")
    else:
        st.warning("Column 'Violation_Type' missing – time-type correlation skipped.")

# ================== VIOLATION TYPES TAB ==================

with tab_type:
    if "Violation_Type" not in filtered.columns:
        st.warning("Column 'Violation_Type' not present in data.")
    else:
        st.subheader("Violation Type Distribution")

        type_counts = (
            filtered.groupby("Violation_Type")["Violation_ID"]
            .count()
            .reset_index()
            .rename(columns={"Violation_ID": "count"})
        )

        if type_counts.empty:
            st.info("No data for selected filters.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                fig_bar = px.bar(
                    type_counts,
                    x="Violation_Type",
                    y="count",
                    title="Counts by Violation Type"
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with col2:
                fig_pie = px.pie(
                    type_counts,
                    names="Violation_Type",
                    values="count",
                    title="Violation Type Share"
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            st.subheader("Top Violation Types (Table)")
            st.dataframe(
                type_counts.sort_values("count", ascending=False),
                use_container_width=True
            )

# ================== HOTSPOTS TAB ==================

with tab_hotspots:
    st.subheader("High-Risk Locations")

    loc_counts = (
        filtered.groupby("Location")["Violation_ID"]
        .count()
        .reset_index()
        .rename(columns={"Violation_ID": "total_violations"})
        .sort_values("total_violations", ascending=False)
    )

    if loc_counts.empty:
        st.info("No location data for current filters.")
    else:
        top_n = st.slider("Top N locations", 5, 50, 10)
        st.dataframe(loc_counts.head(top_n), use_container_width=True)

        fig_loc = px.bar(
            loc_counts.head(top_n),
            x="Location",
            y="total_violations",
            title=f"Top {top_n} High-Risk Locations"
        )
        st.plotly_chart(fig_loc, use_container_width=True)

    if {"Latitude", "Longitude"}.issubset(filtered.columns):
        st.subheader("Spatial Hotspots (Scatter)")
        fig_map = px.scatter(
            filtered,
            x="Longitude",
            y="Latitude",
            color="Violation_Type" if "Violation_Type" in filtered.columns else None,
            title="Violation Hotspots (Lat/Long)"
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Latitude/Longitude columns not found – map not shown.")

# ================== MEDIA ANALYSIS TAB (YOLO) ==================

with tab_media:
    st.subheader("Media-based Traffic Analysis (YOLOv8)")

    st.markdown(
        """
        Upload a **traffic scene image or short video**.  
        For **images**, the system runs a lightweight **YOLOv8 nano** model to detect vehicles, persons and traffic lights,
        and estimates a simple traffic density level.
        """
    )

    uploaded = st.file_uploader(
        "Upload image or video",
        type=["jpg", "jpeg", "png", "mp4", "mov", "avi"]
    )

    if uploaded is not None:
        file_details = {
            "filename": uploaded.name,
            "type": uploaded.type,
            "size_kb": round(len(uploaded.getvalue()) / 1024, 2)
        }
        st.write("**File details:**", file_details)

        # -------- IMAGE CASE --------
        if uploaded.type.startswith("image"):
            img = Image.open(uploaded)
            st.image(img, caption="Original Image", use_column_width=True)

            with st.spinner("Running YOLO detection on image..."):
                annotated_img, counts = detect_on_image(img)
                density_label = classify_density(counts["vehicles"])

            st.subheader("Detection Result")
            st.image(annotated_img, caption="Detected Objects (YOLOv8)", use_container_width=True)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total objects", counts["total_objects"])
            col2.metric("Vehicles", counts["vehicles"])
            col3.metric("Persons", counts["persons"])
            col4.metric("Traffic lights", counts["traffic_lights"])

            st.markdown(f"**Estimated traffic density:** `{density_label}`")

            st.markdown(
                """
                _Interpretation_: This single-frame analysis can be linked to the historical analytics above.  
                For example, dense traffic at night with frequent red-light detections can correlate with
                specific violation types and hotspot locations in the dataset.
                """
            )

        # -------- VIDEO CASE (simple text explanation) --------
        else:
            st.video(uploaded)
            st.markdown(
                """
                ⚙️ **Prototype behaviour for video**  
                - Current version previews the uploaded clip.  
                - A production-ready extension would extract frames (e.g., 1 frame/second),
                  run YOLO on each frame, and aggregate vehicle counts to measure congestion and
                  automatically flag potential violations.
                """
            )
    else:
        st.info("Upload a sample traffic image (recommended) or short video to run YOLO-based analysis.")

# ================== EXPORT TAB ==================

with tab_export:
    st.subheader("Download Filtered Data")

    if len(filtered) == 0:
        st.info("No data to export for current filters.")
    else:
        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download as CSV",
            data=csv_bytes,
            file_name="filtered_violations.csv",
            mime="text/csv"
        )

        json_bytes = filtered.to_json(
            orient="records", date_format="iso"
        ).encode("utf-8")
        st.download_button(
            "⬇ Download as JSON",
            data=json_bytes,
            file_name="filtered_violations.json",
            mime="application/json"
        )

    st.markdown(
        """
These exports satisfy **Milestone 4 – Week 8** requirement for  
_“exportable analytical reports (CSV/JSON)”_.
"""
)
