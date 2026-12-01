import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="DemandCast | Multi-Horizon Forecasting", layout="wide")

@st.cache_data
def load_data():
    hist = pd.read_csv("demandcast_history.csv")
    fcst = pd.read_csv("tft_forecasts.csv")
    return hist, fcst

hist_df, fcst_df = load_data()

st.title("📦 DemandCast: Multi-Horizon Retail Demand Forecasting")
st.markdown("14-Day probabilistic quantile forecasting (**P10 / P50 / P90**) powered by **Temporal Fusion Transformer (TFT)**.")

tab1, tab2 = st.tabs(["📈 14-Day Horizon & Safety Stock Planner", "🧠 Model Architecture & Benchmarks"])

with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Store & SKU Selection")
        store = st.selectbox("Select Store", sorted(fcst_df["store"].unique()))
        sku = st.selectbox("Select Product SKU", sorted(fcst_df["sku"].unique()))
        service_level = st.radio(
            "Target Inventory Service Level",
            ["Balanced (P50 Median)", "High Availability / Peak Buffer (P90 Upper Bound)"],
            index=1
        )
        lead_time = st.slider("Supplier Restock Lead Time (Days)", 1, 14, 7)

    with col2:
        sub_hist = hist_df[(hist_df["store"] == store) & (hist_df["sku"] == sku)].tail(30)
        sub_fcst = fcst_df[(fcst_df["store"] == store) & (fcst_df["sku"] == sku)].copy()
        
        window_fcst = sub_fcst.head(lead_time)
        rec_col = "p90_high" if "P90" in service_level else "p50_median"
        recommended_order = int(np.ceil(window_fcst[rec_col].sum()))
        safety_buffer = int(np.ceil((window_fcst["p90_high"] - window_fcst["p50_median"]).sum()))
        series_wmape = (np.sum(np.abs(sub_fcst["actual_val"] - sub_fcst["p50_median"])) / np.sum(sub_fcst["actual_val"])) * 100

        m1, m2, m3 = st.columns(3)
        m1.metric(f"{lead_time}-Day Recommended Stock", f"{recommended_order} units")
        m2.metric("Safety Stock Buffer (P90 - P50)", f"+{safety_buffer} units")
        m3.metric("Series Forecast WMAPE", f"{series_wmape:.2f}%")

        fig, ax = plt.subplots(figsize=(9, 4))
        hist_x = np.arange(-len(sub_hist), 0)
        fcst_x = np.arange(0, len(sub_fcst))
        
        ax.plot(hist_x, sub_hist["demand"], color="#64748b", label="Historical Demand (Last 30 Days)")
        ax.plot(fcst_x, sub_fcst["actual_val"], color="#0f172a", linestyle="--", marker="o", markersize=4, label="Actual Demand")
        ax.plot(fcst_x, sub_fcst["p50_median"], color="#2563eb", linewidth=2.5, marker="o", markersize=4, label="TFT Median Forecast (P50)")
        ax.fill_between(fcst_x, sub_fcst["p10_low"], sub_fcst["p90_high"], color="#3b82f6", alpha=0.2, label="P10–P90 Uncertainty Interval")
        ax.axvline(0, color="#dc2626", linestyle=":", label="Forecast Origin")
        ax.set_title(f"14-Day Multi-Horizon Quantile Forecast — {store} | {sku}")
        ax.set_xlabel("Days Relative to Forecast Origin")
        ax.set_ylabel("Daily Demand (Units)")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)
        st.pyplot(fig)

    st.subheader("14-Day Forecast Breakdown Table")
    st.dataframe(sub_fcst, use_container_width=True)

with tab2:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall 14-Day MAE", "4.20 units")
    c2.metric("Overall 14-Day RMSE", "5.57 units")
    c3.metric("Overall WMAPE", "2.90%")
    c4.metric("Encoder / Horizon", "30d → 14d")

    st.image("tft_forecast_plot.png", caption="Temporal Fusion Transformer (TFT) Attention & Quantile Validation Plot")
