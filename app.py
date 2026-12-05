"""
HHS Unaccompanied Children (UAC) Program — Predictive Care Load & Placement Demand Platform
Collaborating Organizations: U.S. Department of Health and Human Services (HHS) & Unified Mentor
"""

import os
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="HHS UAC | Care Load & Placement Demand Forecasting",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.15rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #475569;
        margin-bottom: 1.25rem;
    }
    .kpi-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 12px;
        text-align: center;
    }
    .kpi-val {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
    }
    .kpi-lbl {
        font-size: 0.78rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .alert-box {
        padding: 14px 18px;
        border-radius: 8px;
        border-left: 5px solid;
        margin-bottom: 12px;
        background-color: #F8FAFC;
    }
</style>
""", unsafe_allow_html=True)

MODEL_COLORS = {
    "Naive Persistence": "#94A3B8",
    "Moving Average (7D)": "#64748B",
    "SARIMA": "#10B981",
    "Exponential Smoothing": "#F59E0B",
    "Random Forest": "#2563EB",
    "Gradient Boosting": "#8B5CF6",
}


@st.cache_data
def load_all_artifacts():
    """Load preprocessed time series, model KPIs, walk-forward outputs, and 60-day forecasts."""
    if not os.path.exists("data/future_forecasts_60d.csv"):
        from src.model_training import run_full_modeling_pipeline
        run_full_modeling_pipeline()

    df_daily = pd.read_csv("data/daily_continuous_timeseries.csv", parse_dates=["date"])
    eval_df = pd.read_csv("data/model_evaluation_kpis.csv")
    wf_care = pd.read_csv("data/walk_forward_hhs_care.csv", parse_dates=["date"])
    wf_disc = pd.read_csv("data/walk_forward_hhs_discharged.csv", parse_dates=["date"])
    future_df = pd.read_csv("data/future_forecasts_60d.csv", parse_dates=["date"])
    decomp_df = pd.read_csv("data/seasonal_decomposition.csv", parse_dates=["date"])
    with open("data/dataset_summary.json", "r") as f:
        summary = json.load(f)
    return df_daily, eval_df, wf_care, wf_disc, future_df, decomp_df, summary


df_daily, eval_df, wf_care, wf_disc, future_df, decomp_df, summary = load_all_artifacts()

eval_care = eval_df[eval_df["target"] == "hhs_care"].sort_values("RMSE").reset_index(drop=True)
eval_disc = eval_df[eval_df["target"] == "hhs_discharged"].sort_values("RMSE").reset_index(drop=True)
all_models = eval_care["model"].tolist()
best_care_model = eval_care.iloc[0]["model"]
best_disc_model = eval_disc.iloc[0]["model"]

# ==================== SIDEBAR USER CONTROLS ====================
st.sidebar.title("🎛️ Forecasting Controls")
st.sidebar.caption("Configure horizon, active forecasting models, uncertainty intervals, and capacity alerts")

horizon_days = st.sidebar.slider(
    "Forecast Horizon (Days Ahead)",
    min_value=7,
    max_value=60,
    value=30,
    step=1,
    help="Select number of future days to project beyond December 21, 2025.",
)

selected_models = st.sidebar.multiselect(
    "Active Forecasting Models (Model Toggle)",
    options=all_models,
    default=[best_care_model, "SARIMA", "Exponential Smoothing", "Random Forest"]
    if len(set([best_care_model, "SARIMA", "Exponential Smoothing", "Random Forest"])) >= 3
    else all_models[:4],
)
if not selected_models:
    selected_models = [best_care_model]

primary_ci_model = st.sidebar.selectbox(
    "Primary Model for Confidence Intervals",
    options=selected_models,
    index=0,
)

ci_level = st.sidebar.radio(
    "Confidence Interval Band",
    options=["80% & 95% Bands", "95% Band Only", "80% Band Only", "None"],
    index=0,
)

history_window = st.sidebar.select_slider(
    "Historical Context Window",
    options=[60, 90, 180, 365, len(df_daily)],
    value=180,
    format_func=lambda x: "Full History" if x == len(df_daily) else f"Last {x} Days",
)

latest_care = float(df_daily["hhs_care"].iloc[-1])
shelter_capacity = st.sidebar.number_input(
    "Operational Shelter Capacity Threshold",
    min_value=1500,
    max_value=15000,
    value=int(round(latest_care * 1.15, -2)),
    step=100,
    help="Threshold used to compute early-warning capacity breach alerts.",
)

# ==================== EXECUTIVE HEADER ====================
st.markdown('<div class="main-header">🏥 HHS UAC Care Load & Placement Demand Forecasting</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Predictive Time-Series & Machine Learning Intelligence for Proactive Child-Welfare Capacity Planning '
    '| U.S. Department of Health and Human Services & Unified Mentor</div>',
    unsafe_allow_html=True,
)

# Top KPI Row
best_row_care = eval_care.iloc[0]
best_row_disc = eval_disc.iloc[0]
latest_net_pressure = float(df_daily["cbp_transferred"].iloc[-7:].mean() - df_daily["hhs_discharged"].iloc[-7:].mean())
future_primary = future_df[(future_df["model"] == primary_ci_model) & (future_df["horizon_day"] <= horizon_days)]
peak_projected_care = float(future_primary["hhs_care_pred"].max())
breach_prob_horizon = float(
    ((future_primary["hhs_care_upper_95"] > shelter_capacity).mean()) * 100.0
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val">{latest_care:,.0f}</div>
        <div class="kpi-lbl">Latest HHS Care Load</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val">{best_row_care['Forecast_Accuracy (%)']:.1f}%</div>
        <div class="kpi-lbl">Best Care Accuracy ({best_care_model})</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val">{int(best_row_care['Surge_Lead_Time (Days)'])} Days</div>
        <div class="kpi-lbl">Surge Lead Time Warning</div>
    </div>""", unsafe_allow_html=True)

with k4:
    color_np = "#DC2626" if latest_net_pressure > 0 else "#059669"
    sign_np = "+" if latest_net_pressure > 0 else ""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val" style="color:{color_np};">{sign_np}{latest_net_pressure:.1f}/day</div>
        <div class="kpi-lbl">7-Day Net Flow Pressure</div>
    </div>""", unsafe_allow_html=True)

with k5:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-val">{best_row_care['Forecast_Stability_Index']:.3f}</div>
        <div class="kpi-lbl">Forecast Stability Index</div>
    </div>""", unsafe_allow_html=True)

st.write("")

# ==================== TABS ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Future Care Load & CI Forecast",
    "🔄 Discharge Demand & Flow Balance",
    "⚖️ Model Selection & Comparison",
    "🧪 Scenario Comparison View",
    "🔍 Decomposition & Executive Brief",
])

# -------------------------------------------------------------------------
# TAB 1: FUTURE CARE LOAD FORECAST CHART + CONFIDENCE INTERVAL VISUALIZATION
# -------------------------------------------------------------------------
with tab1:
    st.subheader(f"Future HHS Care Load Forecast ({horizon_days}-Day Horizon)")
    st.markdown(
        f"Comparing **{', '.join(selected_models)}** over the next **{horizon_days} days**, "
        f"with confidence bands rendered for **{primary_ci_model}**."
    )

    hist_sub = df_daily.iloc[-history_window:]
    fut_sub = future_df[future_df["horizon_day"] <= horizon_days].copy()

    fig_care = go.Figure()

    # Historical actuals
    fig_care.add_trace(go.Scatter(
        x=hist_sub["date"],
        y=hist_sub["hhs_care"],
        name="Observed HHS Care Load",
        mode="lines",
        line=dict(color="#0F172A", width=2.4),
    ))

    # Confidence intervals for primary model
    prim_f = fut_sub[fut_sub["model"] == primary_ci_model].sort_values("date")
    if ci_level in ["80% & 95% Bands", "95% Band Only"]:
        fig_care.add_trace(go.Scatter(
            x=pd.concat([prim_f["date"], prim_f["date"][::-1]]),
            y=pd.concat([prim_f["hhs_care_upper_95"], prim_f["hhs_care_lower_95"][::-1]]),
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name=f"{primary_ci_model} 95% CI",
        ))
    if ci_level in ["80% & 95% Bands", "80% Band Only"]:
        fig_care.add_trace(go.Scatter(
            x=pd.concat([prim_f["date"], prim_f["date"][::-1]]),
            y=pd.concat([prim_f["hhs_care_upper_80"], prim_f["hhs_care_lower_80"][::-1]]),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.25)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name=f"{primary_ci_model} 80% CI",
        ))

    # Forecast lines for each toggled model
    for m in selected_models:
        m_df = fut_sub[fut_sub["model"] == m].sort_values("date")
        fig_care.add_trace(go.Scatter(
            x=m_df["date"],
            y=m_df["hhs_care_pred"],
            name=f"{m} Forecast",
            mode="lines+markers" if horizon_days <= 21 else "lines",
            line=dict(color=MODEL_COLORS.get(m, "#2563EB"), width=2.3, dash="solid" if m == primary_ci_model else "dash"),
        ))

    # Shelter capacity alert threshold
    fig_care.add_hline(
        y=shelter_capacity,
        line_dash="dot",
        line_color="#DC2626",
        annotation_text=f"Operational Capacity Alert ({shelter_capacity:,})",
        annotation_position="top left",
    )

    fig_care.update_layout(
        title=f"Projected Children in HHS Care (Next {horizon_days} Days)",
        xaxis_title="Date",
        yaxis_title="Children in HHS Care",
        hovermode="x unified",
        height=490,
        legend=dict(orientation="h", y=-0.16),
        margin=dict(t=45, b=30, l=20, r=20),
    )
    st.plotly_chart(fig_care, use_container_width=True)

    # Early-warning capacity status banner
    breach_days = int((prim_f["hhs_care_upper_95"] > shelter_capacity).sum())
    if peak_projected_care >= shelter_capacity:
        st.error(
            f"**Capacity Breach Alert:** Point forecast for **{primary_ci_model}** peaks at **{peak_projected_care:,.0f}** "
            f"children, exceeding the **{shelter_capacity:,}** threshold. Immediate shelter & caseworker scale-up advised."
        )
    elif breach_days > 0:
        st.warning(
            f"**Upper-Tail Risk Warning:** While the central forecast peaks at **{peak_projected_care:,.0f}**, the 95% confidence "
            f"interval crosses the **{shelter_capacity:,}** threshold on **{breach_days} of {horizon_days}** forecast days "
            f"(Tail Breach Exposure: {breach_prob_horizon:.1f}%)."
        )
    else:
        st.success(
            f"**Capacity Status Normal:** Central projection (**{peak_projected_care:,.0f}** peak) and 95% upper bound "
            f"remain safely below the **{shelter_capacity:,}** shelter capacity threshold over the next {horizon_days} days."
        )

    # Multi-day forecast table
    with st.expander("📋 View Daily Forecast Schedule & Confidence Bounds"):
        disp_c = prim_f[["date", "horizon_day", "hhs_care_pred", "hhs_care_lower_80", "hhs_care_upper_80", "hhs_care_lower_95", "hhs_care_upper_95"]].copy()
        disp_c["date"] = disp_c["date"].dt.strftime("%Y-%m-%d")
        disp_c.columns = ["Date", "Horizon (Day)", "Point Forecast", "Lower 80%", "Upper 80%", "Lower 95%", "Upper 95%"]
        st.dataframe(disp_c, use_container_width=True)

# -------------------------------------------------------------------------
# TAB 2: DISCHARGE DEMAND FORECAST PANEL & FLOW BALANCE
# -------------------------------------------------------------------------
with tab2:
    st.subheader(f"Placement & Discharge Demand Forecast ({horizon_days}-Day Horizon)")
    st.markdown(
        "Forecasting daily sponsor placements (`Children discharged from HHS Care`) alongside the net system pressure "
        "(`CBP Transfers − HHS Discharges`) to prevent bottlenecks and reduce children's length of stay."
    )

    col_d1, col_d2 = st.columns([1.4, 1])

    with col_d1:
        fig_disc = go.Figure()
        fig_disc.add_trace(go.Scatter(
            x=hist_sub["date"],
            y=hist_sub["hhs_discharged"],
            name="Observed Discharges",
            mode="lines",
            line=dict(color="#0F172A", width=2.1),
        ))

        prim_d = fut_sub[fut_sub["model"] == primary_ci_model].sort_values("date")
        if ci_level in ["80% & 95% Bands", "95% Band Only"]:
            fig_disc.add_trace(go.Scatter(
                x=pd.concat([prim_d["date"], prim_d["date"][::-1]]),
                y=pd.concat([prim_d["hhs_discharged_upper_95"], prim_d["hhs_discharged_lower_95"][::-1]]),
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name=f"{primary_ci_model} 95% CI",
            ))

        for m in selected_models:
            m_d = fut_sub[fut_sub["model"] == m].sort_values("date")
            fig_disc.add_trace(go.Scatter(
                x=m_d["date"],
                y=m_d["hhs_discharged_pred"],
                name=f"{m} Discharge Forecast",
                mode="lines",
                line=dict(color=MODEL_COLORS.get(m, "#10B981"), width=2.0, dash="solid" if m == primary_ci_model else "dash"),
            ))

        fig_disc.update_layout(
            title=f"Daily Discharge Demand Projection (Next {horizon_days} Days)",
            xaxis_title="Date",
            yaxis_title="Children Discharged / Day",
            hovermode="x unified",
            height=430,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_disc, use_container_width=True)

    with col_d2:
        # Flow Imbalance Monitor (Transfers - Discharges)
        flow_df = hist_sub.copy()
        flow_df["net_pressure"] = flow_df["cbp_transferred"] - flow_df["hhs_discharged"]
        flow_df["pressure_7d_ma"] = flow_df["net_pressure"].rolling(7).mean()

        fig_flow = go.Figure()
        fig_flow.add_trace(go.Bar(
            x=flow_df["date"],
            y=flow_df["net_pressure"],
            name="Daily Net Pressure",
            marker_color=np.where(flow_df["net_pressure"] >= 0, "#EF4444", "#10B981"),
            opacity=0.55,
        ))
        fig_flow.add_trace(go.Scatter(
            x=flow_df["date"],
            y=flow_df["pressure_7d_ma"],
            name="7-Day Rolling Net Pressure",
            line=dict(color="#1E293B", width=2.2),
        ))
        fig_flow.add_hline(y=0, line_dash="dash", line_color="#475569")
        fig_flow.update_layout(
            title="Net Care Pressure (Transfers − Discharges)",
            xaxis_title="Date",
            yaxis_title="Net Children / Day",
            height=430,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_flow, use_container_width=True)

    # Discharge Summary Metrics
    avg_proj_disc = float(prim_d["hhs_discharged_pred"].mean())
    tot_proj_disc = float(prim_d["hhs_discharged_pred"].sum())
    avg_recent_tran = float(df_daily["cbp_transferred"].iloc[-14:].mean())
    proj_balance = avg_recent_tran - avg_proj_disc

    d_m1, d_m2, d_m3, d_m4 = st.columns(4)
    d_m1.metric("Projected Avg Daily Discharges", f"{avg_proj_disc:.1f} children/day")
    d_m2.metric(f"Total {horizon_days}D Placement Demand", f"{tot_proj_disc:,.0f} placements")
    d_m3.metric("Recent 14D Avg Transfers In", f"{avg_recent_tran:.1f} children/day")
    d_m4.metric(
        "Projected Daily Imbalance",
        f"{proj_balance:+.1f} /day",
        delta="Care Load Growing" if proj_balance > 0 else "Care Load Shrinking",
        delta_color="inverse",
    )

# -------------------------------------------------------------------------
# TAB 3: MODEL SELECTION & COMPARISON
# -------------------------------------------------------------------------
with tab3:
    st.subheader("Statistical vs. Machine Learning Model Benchmarking")
    st.markdown("Evaluated using strict time-based holdout splitting (90 days) and multi-horizon walk-forward validation.")

    target_choice = st.radio(
        "Select Target Variable to Benchmark",
        options=["Children in HHS Care (Care Load)", "Children Discharged from HHS Care (Placement Demand)"],
        horizontal=True,
    )
    active_eval = eval_care if "Care Load" in target_choice else eval_disc
    active_wf = wf_care if "Care Load" in target_choice else wf_disc

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig_rmse = px.bar(
            active_eval,
            x="RMSE",
            y="model",
            color="family",
            orientation="h",
            text_auto=".2f",
            title="Walk-Forward Test RMSE (Lower is Better)",
            color_discrete_map={"Baseline": "#94A3B8", "Statistical": "#10B981", "Machine Learning": "#2563EB"},
        )
        fig_rmse.update_layout(yaxis_title="", xaxis_title="RMSE (Children)", yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_rmse, use_container_width=True)

    with col_m2:
        h_melt = active_eval[["model", "H1_MAE", "H7_MAE", "H14_MAE", "H30_MAE"]].melt(
            id_vars=["model"],
            value_vars=["H1_MAE", "H7_MAE", "H14_MAE", "H30_MAE"],
            var_name="Horizon",
            value_name="Horizon_MAE",
        )
        h_melt["Horizon"] = h_melt["Horizon"].str.replace("_MAE", "").str.replace("H", "") + "-Day"
        fig_hor = px.line(
            h_melt,
            x="Horizon",
            y="Horizon_MAE",
            color="model",
            markers=True,
            color_discrete_map=MODEL_COLORS,
            title="Multi-Horizon Error Profile (1D, 7D, 14D, 30D MAE)",
        )
        fig_hor.update_layout(yaxis_title="Mean Absolute Error (Children)")
        st.plotly_chart(fig_hor, use_container_width=True)

    # Walk-forward actual vs predicted chart
    fig_wf = go.Figure()
    fig_wf.add_trace(go.Scatter(
        x=active_wf["date"], y=active_wf["actual"],
        name="Actual Ground Truth", line=dict(color="#0F172A", width=2.4),
    ))
    for m in selected_models:
        fig_wf.add_trace(go.Scatter(
            x=active_wf["date"], y=active_wf[m],
            name=m, line=dict(color=MODEL_COLORS.get(m, "#2563EB"), width=1.8, dash="dash"),
        ))
    fig_wf.update_layout(
        title="90-Day Walk-Forward Out-of-Sample Validation Overlay",
        xaxis_title="Date",
        yaxis_title="Children Count",
        hovermode="x unified",
        height=380,
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    st.markdown("#### Comprehensive Evaluation & Operational KPIs Table")
    display_cols = [
        "model", "family", "MAE", "RMSE", "MAPE (%)", "H1_MAE", "H7_MAE", "H14_MAE", "H30_MAE",
        "Forecast_Accuracy (%)", "Surge_Lead_Time (Days)", "Capacity_Breach_Prob (%)",
        "Forecast_Stability_Index", "Long_Term_Reliability (%)",
    ]
    st.dataframe(active_eval[display_cols], use_container_width=True)

# -------------------------------------------------------------------------
# TAB 4: SCENARIO COMPARISON VIEW
# -------------------------------------------------------------------------
with tab4:
    st.subheader("Interactive Policy & Surge Scenario Simulator")
    st.markdown(
        "Simulate how sudden border intake surges or expanded HHS sponsor placement capacity alter care load "
        "trajectories over the next **{} days**.".format(horizon_days)
    )

    sc_col1, sc_col2, sc_col3 = st.columns(3)
    with sc_col1:
        surge_intake_pct = st.slider("Surge Scenario: CBP Intake Increase (%)", min_value=5, max_value=60, value=25, step=5)
    with sc_col2:
        accel_disc_pct = st.slider("Mitigation Scenario: Discharge Capacity Boost (%)", min_value=5, max_value=60, value=20, step=5)
    with sc_col3:
        st.info(f"**Baseline Reference:** Using **{primary_ci_model}** forecast against **{shelter_capacity:,}** capacity limit.")

    base_sc = future_df[(future_df["model"] == primary_ci_model) & (future_df["horizon_day"] <= horizon_days)].sort_values("date").copy()
    avg_daily_tran = float(df_daily["cbp_transferred"].iloc[-14:].mean())

    # Simulate cumulative delta from Baseline under Surge vs Accelerated Placement
    base_care = base_sc["hhs_care_pred"].values
    base_disc = base_sc["hhs_discharged_pred"].values
    days_arr = np.arange(1, len(base_care) + 1)

    # Surge: additional daily transfers accumulate net load
    extra_daily_in = avg_daily_tran * (surge_intake_pct / 100.0)
    surge_care = base_care + extra_daily_in * days_arr * 0.75  # 75% retention before discharge adjustment

    # Accelerated Placement: higher daily discharges reduce net load
    extra_daily_out = base_disc * (accel_disc_pct / 100.0)
    accel_care = np.maximum(0.0, base_care - np.cumsum(extra_daily_out))

    # Combined Stress + Mitigation
    mitigated_surge_care = np.maximum(0.0, surge_care - np.cumsum(extra_daily_out))

    fig_sc = go.Figure()
    fig_sc.add_trace(go.Scatter(x=base_sc["date"], y=base_care, name="1. Baseline Forecast", line=dict(color="#2563EB", width=2.5)))
    fig_sc.add_trace(go.Scatter(x=base_sc["date"], y=surge_care, name=f"2. Border Surge (+{surge_intake_pct}% Intake)", line=dict(color="#DC2626", width=2.5, dash="dash")))
    fig_sc.add_trace(go.Scatter(x=base_sc["date"], y=accel_care, name=f"3. Accelerated Placement (+{accel_disc_pct}% Discharges)", line=dict(color="#10B981", width=2.5, dash="dot")))
    fig_sc.add_trace(go.Scatter(x=base_sc["date"], y=mitigated_surge_care, name="4. Surge + Placement Boost", line=dict(color="#F59E0B", width=2.2)))
    fig_sc.add_hline(y=shelter_capacity, line_dash="dot", line_color="#991B1B", annotation_text=f"Capacity Limit ({shelter_capacity:,})")

    fig_sc.update_layout(
        title=f"Scenario Comparison: HHS Care Load Impact ({horizon_days}-Day Outlook)",
        xaxis_title="Date",
        yaxis_title="Projected Children in HHS Care",
        hovermode="x unified",
        height=450,
        legend=dict(orientation="h", y=-0.18),
    )
    st.plotly_chart(fig_sc, use_container_width=True)

    sc_summary = pd.DataFrame([
        {
            "Scenario": "Baseline Forecast",
            "End-of-Horizon Care Load": f"{base_care[-1]:,.0f}",
            "Peak Care Load": f"{base_care.max():,.0f}",
            "Days Above Capacity Limit": int((base_care > shelter_capacity).sum()),
            "Recommended Action": "Maintain standard shelter staffing & caseworker ratios",
        },
        {
            "Scenario": f"High-Intake Surge (+{surge_intake_pct}%)",
            "End-of-Horizon Care Load": f"{surge_care[-1]:,.0f}",
            "Peak Care Load": f"{surge_care.max():,.0f}",
            "Days Above Capacity Limit": int((surge_care > shelter_capacity).sum()),
            "Recommended Action": "Activate emergency overflow beds & surge medical personnel",
        },
        {
            "Scenario": f"Accelerated Placement (+{accel_disc_pct}%)",
            "End-of-Horizon Care Load": f"{accel_care[-1]:,.0f}",
            "Peak Care Load": f"{accel_care.max():,.0f}",
            "Days Above Capacity Limit": int((accel_care > shelter_capacity).sum()),
            "Recommended Action": "Decompress facilities & reallocate intake teams to sponsor vetting",
        },
        {
            "Scenario": "Mitigated Surge (Intake + Placement Boost)",
            "End-of-Horizon Care Load": f"{mitigated_surge_care[-1]:,.0f}",
            "Peak Care Load": f"{mitigated_surge_care.max():,.0f}",
            "Days Above Capacity Limit": int((mitigated_surge_care > shelter_capacity).sum()),
            "Recommended Action": "Deploy parallel caseworker overtime to offset inflow spike",
        },
    ])
    st.dataframe(sc_summary, use_container_width=True)

# -------------------------------------------------------------------------
# TAB 5: TIME-SERIES DECOMPOSITION & EXECUTIVE BRIEF
# -------------------------------------------------------------------------
with tab5:
    st.subheader("Time-Series Decomposition & Government Stakeholder Brief")

    decomp_target = st.selectbox(
        "Select Series to Inspect Decomposition",
        options=["Children in HHS Care (hhs_care)", "Children Discharged from HHS Care (hhs_discharged)"],
    )
    prefix = "hhs_care" if "hhs_care)" in decomp_target else "hhs_discharged"

    fig_dec = make_subplots(rows=4, cols=1, shared_xaxes=True, subplot_titles=["Observed", "Trend", "Weekly Seasonality (7-Day)", "Residuals"])
    fig_dec.add_trace(go.Scatter(x=decomp_df["date"], y=decomp_df[f"{prefix}_observed"], line=dict(color="#0F172A")), row=1, col=1)
    fig_dec.add_trace(go.Scatter(x=decomp_df["date"], y=decomp_df[f"{prefix}_trend"], line=dict(color="#2563EB")), row=2, col=1)
    fig_dec.add_trace(go.Scatter(x=decomp_df["date"], y=decomp_df[f"{prefix}_seasonal"], line=dict(color="#10B981")), row=3, col=1)
    fig_dec.add_trace(go.Scatter(x=decomp_df["date"], y=decomp_df[f"{prefix}_resid"], line=dict(color="#EF4444")), row=4, col=1)
    fig_dec.update_layout(height=620, showlegend=False, title_text=f"Additive Seasonal Decomposition: {decomp_target}")
    st.plotly_chart(fig_dec, use_container_width=True)

    st.markdown("### 🏛️ Executive Summary for HHS & Policy Stakeholders")
    st.markdown(f"""
    - **Dataset Scope:** Analyzed **{summary['valid_observed_days']}** reported operational days interpolated to **{summary['continuous_days']}** continuous calendar days (`{summary['start_date']}` to `{summary['end_date']}`).
    - **Macro Care Load Shift:** Daily children in HHS care ranged from a peak of **{summary['hhs_care_max']:,.0f}** down to **{summary['hhs_care_latest']:,.0f}** at the end of 2025 (mean: **{summary['hhs_care_mean']:,.0f}**).
    - **Best Care Load Model:** **{best_care_model}** achieved **{best_row_care['Forecast_Accuracy (%)']:.2f}%** accuracy (RMSE: **{best_row_care['RMSE']:.2f}** children, 7-day MAE: **{best_row_care['H7_MAE']:.2f}**).
    - **Best Placement Demand Model:** **{best_disc_model}** achieved an RMSE of **{best_row_disc['RMSE']:.2f}** daily discharges (MAE: **{best_row_disc['MAE']:.2f}**).
    - **Operational Recommendation:** Adopt a **3–7 day rolling Surge Lead Time** trigger tied to `net_pressure = Transfers - Discharges` so HHS regional directors can pre-stage shelter capacity and sponsor-vetting staff before overcrowding occurs.
    """)

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #94A3B8; font-size: 0.85rem;'>"
    "HHS Unaccompanied Children (UAC) Predictive Intelligence Platform | Unified Mentor ML Internship Project #2"
    "</div>",
    unsafe_allow_html=True,
)
