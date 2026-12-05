"""
Step 1 & Step 2: Time-Series Preparation and Feature Engineering for Forecasting
Implements the analytical methodology for HHS Unaccompanied Alien Children (UAC) Program:
- Convert Date to datetime index and drop empty rows
- Clean numeric fields (including comma-formatted counts)
- Ensure continuity of daily observations (freq='D')
- Handle missing days via time-based linear interpolation + observation mask
- Decompose target series (Children in HHS Care & Children discharged) into trend, seasonality, residuals
- Engineer lag (t-1, t-7, t-14), rolling (7-day & 14-day mean/variance), flow-based (Transfers - Discharges), and calendar features
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose


RAW_TO_CLEAN_COLS = {
    "Date": "date",
    "Children apprehended and placed in CBP custody*": "cbp_apprehended",
    "Children in CBP custody": "cbp_custody",
    "Children transferred out of CBP custody": "cbp_transferred",
    "Children in HHS Care": "hhs_care",
    "Children discharged from HHS Care": "hhs_discharged",
}

US_FEDERAL_HOLIDAYS = {
    # Fixed & major observed federal holiday dates in 2023-2025
    "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19",
    "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19",
    "2024-07-04", "2024-09-02", "2024-10-14", "2024-11-11", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19",
    "2025-07-04", "2025-09-01", "2025-10-13", "2025-11-11", "2025-11-27", "2025-12-25",
}


def load_and_clean_raw(csv_path="HHS_Unaccompanied_Alien_Children_Program.csv"):
    """Load raw HHS CSV, drop empty rows, parse dates, and clean comma-formatted numeric columns."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    raw_rows = len(df)
    df = df.dropna(how="all").copy()
    df = df.rename(columns=RAW_TO_CLEAN_COLS)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    num_cols = ["cbp_apprehended", "cbp_custody", "cbp_transferred", "hhs_care", "hhs_discharged"]
    for col in num_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"[Prep] Loaded {raw_rows} raw rows -> {len(df)} valid reporting days "
          f"({df['date'].min().date()} to {df['date'].max().date()}).")
    return df


def prepare_continuous_timeseries(df_raw):
    """
    Reindex to continuous daily calendar (freq='D'), mark observed vs interpolated days,
    and handle missing days via time-based linear interpolation.
    """
    df = df_raw.set_index("date").sort_index()
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D")

    observed_mask = full_idx.isin(df.index).astype(int)
    df_daily = df.reindex(full_idx)
    df_daily.index.name = "date"
    df_daily["is_observed"] = observed_mask

    num_cols = ["cbp_apprehended", "cbp_custody", "cbp_transferred", "hhs_care", "hhs_discharged"]
    # Time-based linear interpolation for missing reporting days (weekends/holidays)
    df_daily[num_cols] = df_daily[num_cols].interpolate(method="time").ffill().bfill()

    missing_days = int((df_daily["is_observed"] == 0).sum())
    print(f"[Prep] Continuous daily index built: {len(df_daily)} total days "
          f"({df_daily['is_observed'].sum()} observed, {missing_days} interpolated).")
    return df_daily


def decompose_series(df_daily, figures_dir="reports/figures"):
    """
    Decompose both primary series (hhs_care and hhs_discharged) into trend, seasonality (weekly=7),
    and residual components using statsmodels seasonal_decompose.
    """
    os.makedirs(figures_dir, exist_ok=True)
    decomp_results = {}

    for col, title, fname in [
        ("hhs_care", "HHS Care Load (Children in HHS Care)", "decomposition_hhs_care.png"),
        ("hhs_discharged", "Placement Demand (Children Discharged from HHS Care)", "decomposition_hhs_discharged.png"),
    ]:
        res = seasonal_decompose(df_daily[col], model="additive", period=7, extrapolate_trend="period")
        decomp_df = pd.DataFrame({
            f"{col}_observed": res.observed,
            f"{col}_trend": res.trend,
            f"{col}_seasonal": res.seasonal,
            f"{col}_resid": res.resid,
        }, index=df_daily.index)
        decomp_results[col] = decomp_df

        fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
        components = [
            (res.observed, "Observed", "#1E293B"),
            (res.trend, "Trend Component", "#2563EB"),
            (res.seasonal, "Weekly Seasonality (Period=7)", "#10B981"),
            (res.resid, "Residuals", "#EF4444"),
        ]
        for ax, (series, label, color) in zip(axes, components):
            ax.plot(series.index, series.values, color=color, linewidth=1.3)
            ax.set_ylabel(label, fontsize=9, fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.5)
        axes[0].set_title(f"Time-Series Decomposition: {title}", fontsize=13, fontweight="bold", pad=10)
        axes[-1].set_xlabel("Date", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, fname), dpi=250)
        plt.close()

    decomp_all = pd.concat(decomp_results.values(), axis=1)
    print(f"[Prep] Saved seasonal decompositions to {figures_dir}/")
    return decomp_all


def engineer_forecasting_features(df_daily):
    """
    Engineer PRD-specified forecasting features without target leakage:
    - Lag features (t-1, t-7, t-14)
    - Rolling averages & rolling variance (7-day and 14-day)
    - Flow-based signals: Transfers - Discharges (net_pressure), backlog, discharge efficiency
    - Calendar effects: day_of_week, month, holiday proxy
    Note: All rolling/flow features used as predictors are shifted by 1 day (t-1) when forecasting day t.
    """
    df = df_daily.copy()

    # Contemporaneous flow signals (for EDA and lagged feature construction)
    df["net_pressure"] = df["cbp_transferred"] - df["hhs_discharged"]
    df["intake_outflow_ratio"] = df["cbp_transferred"] / (df["hhs_discharged"] + 1.0)
    df["cbp_backlog_delta"] = df["cbp_apprehended"] - df["cbp_transferred"]
    df["discharge_rate_pct"] = (df["hhs_discharged"] / (df["hhs_care"] + 1.0)) * 100.0

    # Calendar features (known in advance at forecast time)
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["day_of_year"] = df.index.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday_proxy"] = df.index.strftime("%Y-%m-%d").isin(US_FEDERAL_HOLIDAYS).astype(int)
    # Cyclical encodings
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # Lag & rolling features computed strictly from past observations (shifted >= 1)
    signal_cols = ["hhs_care", "hhs_discharged", "cbp_transferred", "cbp_apprehended", "cbp_custody", "net_pressure"]
    for col in signal_cols:
        for lag in [1, 7, 14]:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    for col in ["hhs_care", "hhs_discharged", "net_pressure", "cbp_transferred"]:
        shifted = df[col].shift(1)
        df[f"{col}_roll_mean_7"] = shifted.rolling(7).mean()
        df[f"{col}_roll_var_7"] = shifted.rolling(7).var()
        df[f"{col}_roll_std_7"] = shifted.rolling(7).std()
        df[f"{col}_roll_mean_14"] = shifted.rolling(14).mean()
        df[f"{col}_roll_var_14"] = shifted.rolling(14).var()
        df[f"{col}_roll_std_14"] = shifted.rolling(14).std()

    # Short-term momentum (7-day diff)
    df["hhs_care_diff_1"] = df["hhs_care_lag_1"] - df["hhs_care"].shift(2)
    df["hhs_care_diff_7"] = df["hhs_care_lag_1"] - df["hhs_care"].shift(8)
    df["hhs_discharged_diff_7"] = df["hhs_discharged_lag_1"] - df["hhs_discharged"].shift(8)

    print(f"[Features] Engineered {df.shape[1]} total columns across {len(df)} daily rows.")
    return df


def run_data_pipeline(csv_path="HHS_Unaccompanied_Alien_Children_Program.csv", data_dir="data", figures_dir="reports/figures"):
    """Execute full time-series preparation, decomposition, and feature engineering."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df_raw = load_and_clean_raw(csv_path)
    df_daily = prepare_continuous_timeseries(df_raw)
    decomp_df = decompose_series(df_daily, figures_dir=figures_dir)
    df_features = engineer_forecasting_features(df_daily)

    # Save artifacts
    df_raw.to_csv(os.path.join(data_dir, "cleaned_reported_days.csv"), index=False)
    df_daily.to_csv(os.path.join(data_dir, "daily_continuous_timeseries.csv"))
    decomp_df.to_csv(os.path.join(data_dir, "seasonal_decomposition.csv"))
    df_features.to_csv(os.path.join(data_dir, "featured_timeseries.csv"))

    # Save summary metadata
    summary = {
        "raw_total_rows": 1170,
        "valid_observed_days": int(df_daily["is_observed"].sum()),
        "interpolated_days": int((df_daily["is_observed"] == 0).sum()),
        "continuous_days": int(len(df_daily)),
        "start_date": str(df_daily.index.min().date()),
        "end_date": str(df_daily.index.max().date()),
        "hhs_care_mean": round(float(df_daily["hhs_care"].mean()), 2),
        "hhs_care_max": round(float(df_daily["hhs_care"].max()), 2),
        "hhs_care_min": round(float(df_daily["hhs_care"].min()), 2),
        "hhs_care_latest": round(float(df_daily["hhs_care"].iloc[-1]), 2),
        "hhs_discharged_mean": round(float(df_daily["hhs_discharged"].mean()), 2),
        "hhs_discharged_max": round(float(df_daily["hhs_discharged"].max()), 2),
        "hhs_discharged_latest": round(float(df_daily["hhs_discharged"].iloc[-1]), 2),
        "net_pressure_mean": round(float((df_daily["cbp_transferred"] - df_daily["hhs_discharged"]).mean()), 2),
        "p75_care_threshold": round(float(df_daily["hhs_care"].quantile(0.75)), 2),
        "p90_care_threshold": round(float(df_daily["hhs_care"].quantile(0.90)), 2),
    }
    with open(os.path.join(data_dir, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    print(f"[Prep] All prepared datasets saved in '{data_dir}/'")
    return df_raw, df_daily, df_features, summary


if __name__ == "__main__":
    run_data_pipeline()
