# 📦 DemandCast: Multi-Horizon Retail Demand Forecasting (TFT)

An end-to-end probabilistic demand forecasting and inventory replenishment dashboard built with **PyTorch Forecasting (Temporal Fusion Transformer)** and **Streamlit** to generate calibrated multi-horizon quantile forecasts and dynamic safety stock recommendations.

🔴 **Live Interactive App:** [Launch DemandCast on Streamlit Cloud](https://demandcast-demand-forecasting.streamlit.app/)

---

## 🚀 Key Results & Benchmarks
- **14-Day Forecast MAE:** `4.20 units`
- **14-Day Forecast RMSE:** `5.57 units`
- **Weighted MAPE (WMAPE):** `2.90%`
- **Forecast Window:** `30-day` historical encoder lookback $\rightarrow$ `14-day` multi-horizon quantile decoder
- **Loss Objective:** Multi-Quantile Loss (`P10 / P50 / P90`) for calibrated uncertainty intervals

---

## 📊 TFT Quantile & Attention Forecast
![TFT Forecast Plot](tft_forecast_plot.png)

---

## 🧠 Model Architecture & Pipeline
DemandCast transforms historical store-SKU demand series and calendar covariates into actionable replenishment targets through a 4-stage deep learning pipeline:

| Stage | Component | Configuration / Details |
| :--- | :--- | :--- |
| **1. Feature Engineering** | Temporal & Static Covariates | Combines static store/SKU IDs with known future calendar features (`day_of_week`, `month`, `is_weekend`, `is_promo`) |
| **2. Sequence Encoding** | Variable Selection & LSTM | Filters feature relevance via Gated Residual Networks (GRNs) across a `30-day` lookback encoder |
| **3. Multi-Horizon Decoding** | Temporal Fusion Attention | Interpretable multi-head self-attention captures long-range seasonality across a `14-day` forecast horizon |
| **4. Inventory Optimization** | Quantile Safety Stock Engine | Computes lead-time order quantities (`1–14 days`) and `P90 - P50` safety buffers per Store-SKU pair |

---

## ✨ Key Dashboard Features
- **Store & SKU Drill-Down:** Filter forecasts across individual retail store locations and product SKUs with live series-level WMAPE tracking.
- **Probabilistic Uncertainty Bands (`P10 / P50 / P90`):** Visualizes median demand (`P50`) alongside lower (`P10`) and upper (`P90`) confidence intervals to prevent stockouts during promotional spikes.
- **Interactive Replenishment Calculator:** Dynamically adjusts recommended restock order quantities and safety stock buffers based on supplier lead times (`1` to `14` days) and target service levels.

---

## 📁 Repository Structure
- `app.py` — Interactive Streamlit demand forecasting and safety stock planner
- `Prog_3.ipynb` — Google Colab training and evaluation notebook for the Temporal Fusion Transformer
- `demandcast_history.csv` — Historical store-SKU demand time series
- `tft_forecasts.csv` — 14-day multi-horizon quantile predictions (`P10`, `P50`, `P90`)
- `tft_forecast_plot.png` — Validation plot comparing actual demand against TFT quantile intervals
- `requirements.txt` — Lightweight deployment dependencies (`streamlit`, `pandas`, `numpy`, `matplotlib`)
- `README.md` — Project documentation and benchmark overview

---

## ⚙️ Run Locally

    git clone https://github.com/Jeffrin-I/DemandCast-Demand-Forecasting.git
    cd DemandCast-Demand-Forecasting
    pip install -r requirements.txt
    streamlit run app.py
