# 📦 DemandCast: Multi-Horizon Retail Demand Forecasting (TFT)

An end-to-end probabilistic demand forecasting and inventory replenishment dashboard built with **PyTorch Forecasting (Temporal Fusion Transformer)** and **Streamlit**.

## 🚀 Key Results & Benchmarks
- **14-Day Forecast MAE:** `4.20 units`
- **14-Day Forecast RMSE:** `5.57 units`
- **Weighted MAPE (WMAPE):** `2.90%`
- **Architecture:** Temporal Fusion Transformer (`30-day` encoder lookback $\rightarrow$ `14-day` multi-horizon quantile decoder)

## 📊 TFT Quantile & Attention Forecast
![TFT Forecast Plot](tft_forecast_plot.png)

## 🧠 Architecture & Features
1. **Temporal Fusion Transformer (TFT):** Models static store/SKU metadata alongside known future covariates (`day_of_week`, `month`, `is_weekend`, `is_promo`) using multi-head interpretable attention.
2. **Probabilistic Uncertainty Bands (P10 / P50 / P90):** Outputs calibrated quantile intervals using `QuantileLoss` rather than brittle single-point estimates.
3. **Replenishment & Safety Stock Calculator:** Computes lead-time order quantities and P90 safety stock buffers per store-SKU pair.

## ⚙️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py