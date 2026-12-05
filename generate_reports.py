"""
Generates all written deliverables for:
Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program & Unified Mentor)
1. Technical Research Paper (reports/RESEARCH_PAPER.md, .docx, .pdf)
2. Executive Summary for Government Stakeholders (reports/EXECUTIVE_SUMMARY.md, .docx, .pdf)
"""

import os
import json
import re
import pandas as pd
import numpy as np

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors


def _df_to_md_table(df):
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join(":---:" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join([header, sep] + rows)


def build_markdown_documents():
    with open("data/dataset_summary.json", "r") as f:
        summary = json.load(f)
    eval_df = pd.read_csv("data/model_evaluation_kpis.csv")
    future_df = pd.read_csv("data/future_forecasts_60d.csv")

    eval_care = eval_df[eval_df["target"] == "hhs_care"].sort_values("RMSE").reset_index(drop=True)
    eval_disc = eval_df[eval_df["target"] == "hhs_discharged"].sort_values("RMSE").reset_index(drop=True)

    best_care = eval_care.iloc[0]
    best_disc = eval_disc.iloc[0]

    care_tbl_cols = ["model", "family", "MAE", "RMSE", "MAPE (%)", "H1_MAE", "H7_MAE", "H14_MAE", "H30_MAE",
                     "Forecast_Accuracy (%)", "Surge_Lead_Time (Days)", "Capacity_Breach_Prob (%)", "Forecast_Stability_Index"]
    care_md_table = _df_to_md_table(eval_care[care_tbl_cols])
    disc_md_table = _df_to_md_table(eval_disc[care_tbl_cols])

    fut_best = future_df[future_df["model"] == best_care["model"]]
    care_30d_end = float(fut_best[fut_best["horizon_day"] == 30]["hhs_care_pred"].iloc[0])
    care_60d_end = float(fut_best[fut_best["horizon_day"] == 60]["hhs_care_pred"].iloc[0])
    disc_30d_avg = float(future_df[(future_df["model"] == best_disc["model"]) & (future_df["horizon_day"] <= 30)]["hhs_discharged_pred"].mean())

    research_md = f"""# Predictive Forecasting of Care Load & Placement Demand for the HHS Unaccompanied Children (UAC) Program

**Authors:** Machine Learning & Time-Series Research Team  
**Collaborating Organizations:** U.S. Department of Health and Human Services (HHS) & Unified Mentor  
**Domain:** Government Healthcare Operations, Child-Welfare Capacity Planning & Time-Series Machine Learning  
**Date:** December 2026  

---

## Abstract

The U.S. Department of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) Program operates in a high-uncertainty operational environment where border apprehensions, federal transfers, and sponsor placement velocities fluctuate rapidly. Reactive capacity planning exposes federal shelters to overcrowding, medical staff burnout, and prolonged child stays. This paper develops and validates a multi-horizon predictive forecasting framework that models both **active HHS Care Load** (`Children in HHS Care`) and **short-term Placement/Discharge Demand** (`Children discharged from HHS Care`). Using {summary['valid_observed_days']} operational reporting days reconstructed into a continuous {summary['continuous_days']}-day time series ({summary['start_date']} to {summary['end_date']}), we engineer lag, rolling-moment, flow-pressure (`Transfers - Discharges`), and calendar features, and systematically benchmark Baseline (Naive Persistence, 7-Day Moving Average), Statistical (**SARIMA**, **Holt-Winters Exponential Smoothing**), and Machine Learning (**Random Forest**, **Gradient Boosting**) models using strict walk-forward validation. On 90-day out-of-sample Care Load forecasting, **{best_care['model']}** achieves **{best_care['Forecast_Accuracy (%)']:.2f}%** accuracy (MAE = {best_care['MAE']:.2f}, RMSE = {best_care['RMSE']:.2f}, 7-Day Horizon MAE = {best_care['H7_MAE']:.2f}), providing up to **{int(best_care['Surge_Lead_Time (Days)'])} days** of surge lead time. For Placement Demand, **{best_disc['model']}** achieves an RMSE of {best_disc['RMSE']:.2f} daily discharges (MAE = {best_disc['MAE']:.2f}). A live Streamlit intelligence dashboard translates these predictions, 80%/95% confidence bands, and policy surge scenarios into proactive shelter and staffing decisions.

---

## 1. Background and Context

Under federal statute, U.S. Customs and Border Protection (CBP) transfers unaccompanied children to HHS custody for shelter care, medical screening, case management, and safe unification with vetted sponsors. Historical dashboards track yesterday's census, yet HHS operational leaders require forward-looking foresight to answer three mission-critical questions:
1. **How many children will be under HHS care in the coming 7 to 60 days?**
2. **Will daily sponsor placement (discharge) velocity offset incoming CBP transfers?**
3. **When must emergency shelter beds, pediatric clinicians, and caseworkers be scaled up ahead of a surge?**

Transitioning from descriptive reporting to predictive time-series intelligence shifts HHS from reactive crisis mitigation to proactive child-welfare resource management.

---

## 2. Problem Statement & Objectives

### 2.1 Problem Statement
Despite comprehensive daily tracking across CBP apprehension, custody, transfer, HHS care census, and HHS discharge stages, operational planning currently lacks:
- Short- and medium-term quantitative forecasts of children in HHS care.
- Predictive estimates of daily sponsor discharge/placement demand.
- Probabilistic early-warning indicators of upcoming net-intake stress and shelter capacity breaches.

### 2.2 Primary & Secondary Objectives
- **Primary Objectives:** Forecast `Children in HHS Care`, quantify future intake-exit imbalance (`Transfers - Discharges`), and predict short-term discharge demand.
- **Secondary Objectives:** Deliver advance surge warnings for healthcare planners, quantify prediction uncertainty via 80% and 95% confidence intervals, and benchmark Statistical vs. Machine Learning forecasting architectures.

---

## 3. Dataset Description & Exploratory Data Analysis

The operational dataset (`HHS_Unaccompanied_Alien_Children_Program.csv`) contains 1,170 rows in the raw export, of which 450 trailing rows are blank and **{summary['valid_observed_days']} rows** represent valid daily government reporting records spanning **{summary['start_date']}** through **{summary['end_date']}**.

### 3.1 Schema & Operational Pipeline Roles
| Column Name | Clean Identifier | Pipeline Stage & Analytical Role | Observed Mean | Observed Range |
| :--- | :--- | :--- | :---: | :---: |
| `Date` | `date` | Daily reporting timestamp | — | {summary['start_date']} to {summary['end_date']} |
| `Children apprehended and placed in CBP custody*` | `cbp_apprehended` | Upstream border intake volume | 93.52 | 0 – 333 |
| `Children in CBP custody` | `cbp_custody` | Active CBP holding queue | 171.49 | 7 – 531 |
| `Children transferred out of CBP custody` | `cbp_transferred` | Daily inflow entering HHS shelters | 128.67 | 0 – 440 |
| `Children in HHS Care` | `hhs_care` | **Primary Target 1:** Active HHS care load | {summary['hhs_care_mean']:,.1f} | {summary['hhs_care_min']:,.0f} – {summary['hhs_care_max']:,.0f} |
| `Children discharged from HHS Care` | `hhs_discharged` | **Primary Target 2:** Placement demand | {summary['hhs_discharged_mean']:,.1f} | 0 – {summary['hhs_discharged_max']:,.0f} |

### 3.2 Key EDA Insights
- **Reporting Cadence & Missing Days:** Operational reporting primarily occurs Sunday through Thursday (only 2 Friday reports across 3 years; Saturdays/holidays omitted), yielding {summary['interpolated_days']} non-reporting calendar days out of {summary['continuous_days']} total days.
- **Macro Regime Shift:** HHS care load peaked at **{summary['hhs_care_max']:,.0f}** children in 2023–2024 before undergoing a sustained structural contraction to **{summary['hhs_care_latest']:,.0f}** by December 21, 2025, making strict chronological validation critical to avoid non-stationary leakage.
- **Flow Balance:** Mean daily net pressure (`cbp_transferred - hhs_discharged`) across the full horizon averaged **{summary['net_pressure_mean']:+.2f} children/day**, directly governing long-run accumulation or decompression of shelter census.

---

## 4. Analytical Methodology (Step-by-Step)

### 4.1 Step 1 – Time-Series Preparation & Decomposition
1. **Ingestion & Parsing:** Stripped 450 blank trailing rows, parsed `Date` into `datetime64`, and stripped thousands commas from `Children in HHS Care`.
2. **Daily Continuity & Missing-Day Imputation:** Reindexed onto a continuous daily calendar (`freq='D'`, {summary['continuous_days']} days), tagged `is_observed` (1 for reported, 0 for missing), and applied time-based linear interpolation across weekends and federal holidays.
3. **Additive Seasonal Decomposition:** Applied `seasonal_decompose(..., model='additive', period=7)` to separate both targets into long-run Trend, recurring 7-day Weekly Seasonality (reflecting weekday sponsor processing vs. weekend pauses), and stochastic Residuals.

### 4.2 Step 2 – Feature Engineering for Forecasting
To prevent future data leakage, all lag and rolling predictors for target day $t$ were constructed strictly from observations up to $t - 1$:
- **Lag Features:** $t - 1$, $t - 7$, and $t - 14$ values for `hhs_care`, `hhs_discharged`, `cbp_transferred`, `cbp_apprehended`, `cbp_custody`, and `net_pressure`.
- **Rolling Moments:** Shifted 7-day and 14-day rolling means and rolling variances (`roll_mean_7`, `roll_var_7`, `roll_mean_14`, `roll_var_14`) capturing local momentum and volatility regimes.
- **Flow-Based Signals:** `net_pressure = cbp_transferred - hhs_discharged` (net shelter accumulation indicator) and momentum differences (`diff_1`, `diff_7`).
- **Calendar & Cyclical Effects:** Day-of-week, month, quarter, weekend indicator, US federal holiday proxy indicator, and sine/cosine cyclical encodings.

### 4.3 Step 3 – Train–Test Strategy & Walk-Forward Validation
Random splitting is invalid for autocorrelated time series. We enforced:
1. **Strict Chronological Holdout:** The final **90 days** were reserved strictly for out-of-sample testing using rolling 7-day operational planning blocks.
2. **Multi-Horizon Walk-Forward Validation:** Expanding-window forecasts evaluated at four distinct origins across horizons of **1-day, 7-day, 14-day, and 30-day** ahead via recursive multi-step prediction.

### 4.4 Step 4 – Forecasting Models Benchmarked
- **Baseline Models:** Naive Persistence ($\hat{{y}}_{{t+h}} = y_t$) and Recursive 7-Day Moving Average.
- **Statistical Models:** Seasonal ARIMA (`SARIMAX(1,1,1)(1,0,1,7)`) and Holt-Winters Damped Additive Exponential Smoothing (`seasonal_periods=7`).
- **Machine Learning Models:** Random Forest Regressor (180 trees, max depth 10) and Gradient Boosting Regressor (180 stages, learning rate 0.05) utilizing recursive multi-step rollout over all 40 engineered features.

---

## 5. Model Evaluation & KPI Results

### 5.1 Care Load Forecasting Performance (`Children in HHS Care`)
{care_md_table}

### 5.2 Placement / Discharge Demand Performance (`Children discharged from HHS Care`)
{disc_md_table}

### 5.3 Comparative Findings
- **Care Load (`hhs_care`):** Because daily care census is a high-inertia stock variable driven by cumulative prior inventory, **{best_care['model']}** achieves the lowest RMSE (**{best_care['RMSE']:.2f}** children) and **{best_care['Forecast_Accuracy (%)']:.2f}%** accuracy, with a Forecast Stability Index of **{best_care['Forecast_Stability_Index']:.4f}**.
- **Placement Demand (`hhs_discharged`):** Daily discharges behave as a volatile weekday-dependent flow variable. **{best_disc['model']}** achieves the strongest out-of-sample RMSE (**{best_disc['RMSE']:.2f}** discharges/day), demonstrating how statistical/ML weekly-seasonality capture outperforms naive persistence on multi-day horizons.
- **Horizon Error Dynamics:** Short-term 1-day and 7-day errors remain tightly bounded across top models, while 30-day MAE widens as forecast uncertainty compounds ($\propto \sqrt{{h}}$), reinforcing why 80% and 95% confidence bands are essential for capacity planning.

---

## 6. Forward Outlook & Strategic Recommendations

Using full historical calibration through {summary['end_date']}, the top model projects HHS Care Load at **{care_30d_end:,.0f}** children at Day 30 and **{care_60d_end:,.0f}** children at Day 60, alongside an average 30-day placement demand of **{disc_30d_avg:.1f}** discharges/day.

### Actionable Recommendations for HHS Operations
1. **Deploy Automated 7-Day Net-Pressure Triggers:** Monitor rolling 7-day `cbp_transferred - hhs_discharged`. Whenever net pressure turns positive for 3+ consecutive days and the 95% upper CI crosses 85% of regional shelter beds, initiate surge staffing protocols.
2. **Align Caseworker Shifts with Weekly Seasonality:** Seasonal decomposition confirms strong weekday-vs-weekend discharge asymmetry. Expanding weekend sponsor-vetting and release processing reduces Monday backlog spikes and lowers overall length of stay.
3. **Adopt Dual-Model Production Ensemble:** Use **{best_care['model']}** for short-term shelter census budgeting and **{best_disc['model']}** for daily sponsor-placement caseworker scheduling, refreshed daily via automated ingestion.
4. **Institutionalize Scenario Stress-Testing:** Regularly run the Streamlit dashboard's *High-Intake Surge (+25%)* simulation ahead of seasonal migration peaks to pre-contract temporary influx care facilities.

---

## 7. Conclusion

This project transforms the HHS UAC dataset from a retrospective ledger into a proactive predictive intelligence system. By combining continuous time-series cleaning, domain-grounded flow features (`Transfers - Discharges`), strict walk-forward validation, and multi-model confidence intervals, HHS decision-makers gain reliable advance visibility into both care load and placement demand—directly supporting safer shelter operations, reduced staff burnout, and faster child-sponsor unification.
"""

    exec_md = f"""# Executive Summary for Government Stakeholders
## Predictive Forecasting of Care Load & Placement Demand — HHS UAC Program

**Prepared For:** U.S. Department of Health and Human Services (HHS) Leadership & Program Planners  
**Program:** Unaccompanied Alien Children (UAC) Care & Placement Operations  
**Prepared By:** Unified Mentor Machine Learning Team  
**Date:** December 2026  

---

### Purpose & Strategic Value
Federal child-welfare operations cannot rely solely on backward-looking census reports during sudden shifts in border transfers. This initiative establishes an **AI-powered early-warning and capacity forecasting platform** built on {summary['valid_observed_days']} operational reporting days ({summary['start_date']} to {summary['end_date']}, interpolated to {summary['continuous_days']} continuous calendar days).

### Headline Operational Findings
- **Current Baseline (as of {summary['end_date']}):** Active HHS Care Load stands at **{summary['hhs_care_latest']:,.0f}** children (down from a historical peak of **{summary['hhs_care_max']:,.0f}**), with an average daily discharge pace of **{summary['hhs_discharged_mean']:.1f}** children/day across the multi-year record.
- **Care Load Forecast Accuracy:** Out-of-sample 90-day walk-forward validation confirms that **{best_care['model']}** predicts HHS Care Load with **{best_care['Forecast_Accuracy (%)']:.2f}%** accuracy (MAE: **{best_care['MAE']:.1f}** children, 7-day horizon MAE: **{best_care['H7_MAE']:.1f}**).
- **Placement Demand Forecasting:** **{best_disc['model']}** forecasts daily sponsor discharges with an RMSE of **{best_disc['RMSE']:.2f}** children/day, capturing strong weekday release cycles.
- **Advance Surge Warning:** The net flow indicator (`Transfers - Discharges`) paired with predictive thresholds delivers **{int(best_care['Surge_Lead_Time (Days)'])} days of advance lead time** before sustained shelter growth.
- **30–60 Day Forward Outlook:** Baseline projections place HHS Care Load near **{care_30d_end:,.0f}** children in 30 days and **{care_60d_end:,.0f}** children in 60 days, with ~**{disc_30d_avg:.1f}** daily placements required to maintain equilibrium.

### Immediate Policy & Resource Recommendations
| Priority | Operational Action | Expected Child-Welfare Impact |
| :---: | :--- | :--- |
| **1** | **Activate 95% Confidence Band Thresholds** | Trigger overflow bed contracting whenever the 95% upper forecast crosses regional shelter capacity, preventing overcrowding. |
| **2** | **Bridge Weekend Placement Bottlenecks** | Expand Friday–Sunday sponsor verification shifts to smooth weekly seasonality and shorten average child length of stay. |
| **3** | **Track Daily Net Flow Imbalance** | Monitor 7-day rolling `CBP Transfers - HHS Discharges` as an early-warning indicator for medical and caseworker surge deployment. |
| **4** | **Run Pre-Season Surge Drills** | Use the live Streamlit *Scenario Comparison View* to test +25% border intake spikes against accelerated placement capacity. |
"""

    os.makedirs("reports", exist_ok=True)
    with open("reports/RESEARCH_PAPER.md", "w", encoding="utf-8") as f:
        f.write(research_md)
    with open("reports/EXECUTIVE_SUMMARY.md", "w", encoding="utf-8") as f:
        f.write(exec_md)
    print("Generated Markdown reports: reports/RESEARCH_PAPER.md and reports/EXECUTIVE_SUMMARY.md")


def compile_docx(md_path, docx_path, embed_figures=True):
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    in_table = False
    table_rows = []

    def flush_table():
        nonlocal table_rows, in_table
        if not table_rows:
            return
        cols_count = max(len(r) for r in table_rows)
        t = doc.add_table(rows=len(table_rows), cols=cols_count)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r_idx, row in enumerate(table_rows):
            for c_idx, cell_text in enumerate(row):
                if c_idx < cols_count:
                    cell = t.cell(r_idx, c_idx)
                    cell.text = cell_text.replace("**", "")
                    if r_idx == 0:
                        for p in cell.paragraphs:
                            for run in p.runs:
                                run.bold = True
        t.style = "Light Shading Accent 1"
        doc.add_paragraph("")
        table_rows = []
        in_table = False

    for line in lines:
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.split("|")[1:-1]]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            table_rows.append(cells)
            in_table = True
            continue
        elif in_table:
            flush_table()

        if not s or s == "---":
            continue

        if s.startswith("# "):
            h = doc.add_heading(s[2:].replace("**", ""), level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif s.startswith("## "):
            title = s[3:].replace("**", "")
            doc.add_heading(title, level=1)
            if embed_figures:
                low = title.lower()
                if "dataset description" in low and os.path.exists("reports/figures/historical_trends_flow.png"):
                    doc.add_picture("reports/figures/historical_trends_flow.png", width=Inches(6.2))
                elif "analytical methodology" in low:
                    if os.path.exists("reports/figures/decomposition_hhs_care.png"):
                        doc.add_picture("reports/figures/decomposition_hhs_care.png", width=Inches(6.2))
                    if os.path.exists("reports/figures/feature_importance.png"):
                        doc.add_picture("reports/figures/feature_importance.png", width=Inches(5.8))
                elif "model evaluation" in low:
                    if os.path.exists("reports/figures/walk_forward_validation.png"):
                        doc.add_picture("reports/figures/walk_forward_validation.png", width=Inches(6.2))
                    if os.path.exists("reports/figures/model_comparison_horizon.png"):
                        doc.add_picture("reports/figures/model_comparison_horizon.png", width=Inches(6.2))
                elif "forward outlook" in low and os.path.exists("reports/figures/future_forecast_ci.png"):
                    doc.add_picture("reports/figures/future_forecast_ci.png", width=Inches(6.2))
        elif s.startswith("### "):
            doc.add_heading(s[4:].replace("**", ""), level=2)
        elif s.startswith("- ") or s.startswith("* "):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(s[2:].replace("**", "").replace("`", ""))
        elif re.match(r"^\d+\.\s", s):
            p = doc.add_paragraph(style="List Number")
            p.add_run(re.sub(r"^\d+\.\s", "", s).replace("**", "").replace("`", ""))
        else:
            p = doc.add_paragraph()
            p.add_run(s.replace("**", "").replace("`", "").replace("$$", "").replace("$", ""))

    flush_table()
    doc.save(docx_path)
    print(f"Compiled DOCX: {docx_path}")


def compile_pdf(md_path, pdf_path, embed_figures=True):
    doc = SimpleDocTemplate(pdf_path, pagesize=letter, leftMargin=45, rightMargin=45, topMargin=45, bottomMargin=45)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("T", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=16, leading=20,
                                 textColor=colors.HexColor("#0F172A"), alignment=1, spaceAfter=10)
    h1_style = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                              textColor=colors.HexColor("#1E293B"), spaceBefore=10, spaceAfter=4, keepWithNext=True)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, leading=14,
                              textColor=colors.HexColor("#2563EB"), spaceBefore=8, spaceAfter=3, keepWithNext=True)
    body_style = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=9, leading=12.5,
                                textColor=colors.HexColor("#334155"), spaceAfter=4.5)
    bullet_style = ParagraphStyle("BL", parent=body_style, leftIndent=12, spaceAfter=2.5)

    def clean_p(txt):
        txt = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        txt = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", txt)
        txt = re.sub(r"`(.*?)`", r"<i>\1</i>", txt)
        txt = txt.replace("$", "&#36;")
        return txt

    story = []
    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    in_table = False
    table_rows = []

    def flush_table():
        nonlocal table_rows, in_table
        if not table_rows:
            return
        cols_count = max(len(r) for r in table_rows)
        tbl_data = []
        for r_idx, row in enumerate(table_rows):
            rc = []
            for val in row:
                st_cell = ParagraphStyle("THC" if r_idx == 0 else "TDC", parent=body_style,
                                         fontSize=6.8 if cols_count > 6 else 7.8,
                                         leading=8.5,
                                         textColor=colors.white if r_idx == 0 else colors.HexColor("#1E293B"))
                rc.append(Paragraph(clean_p(val), st_cell))
            while len(rc) < cols_count:
                rc.append(Paragraph("", body_style))
            tbl_data.append(rc)

        t = Table(tbl_data, hAlign="CENTER")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]))
        story.append(t)
        story.append(Spacer(1, 7))
        table_rows = []
        in_table = False

    for line in lines:
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.split("|")[1:-1]]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            table_rows.append(cells)
            in_table = True
            continue
        elif in_table:
            flush_table()

        if not s or s == "---":
            continue

        if s.startswith("# "):
            story.append(Paragraph(clean_p(s[2:]), title_style))
            story.append(Spacer(1, 4))
        elif s.startswith("## "):
            title = s[3:]
            story.append(Paragraph(clean_p(title), h1_style))
            if embed_figures:
                low = title.lower()
                if "dataset description" in low and os.path.exists("reports/figures/historical_trends_flow.png"):
                    story.append(Image("reports/figures/historical_trends_flow.png", width=470, height=265))
                    story.append(Spacer(1, 5))
                elif "analytical methodology" in low:
                    if os.path.exists("reports/figures/decomposition_hhs_care.png"):
                        story.append(Image("reports/figures/decomposition_hhs_care.png", width=460, height=290))
                        story.append(Spacer(1, 5))
                    if os.path.exists("reports/figures/feature_importance.png"):
                        story.append(Image("reports/figures/feature_importance.png", width=440, height=230))
                        story.append(Spacer(1, 5))
                elif "model evaluation" in low:
                    if os.path.exists("reports/figures/walk_forward_validation.png"):
                        story.append(Image("reports/figures/walk_forward_validation.png", width=470, height=265))
                        story.append(Spacer(1, 5))
                    if os.path.exists("reports/figures/model_comparison_horizon.png"):
                        story.append(Image("reports/figures/model_comparison_horizon.png", width=480, height=195))
                        story.append(Spacer(1, 5))
                elif "forward outlook" in low and os.path.exists("reports/figures/future_forecast_ci.png"):
                    story.append(Image("reports/figures/future_forecast_ci.png", width=470, height=220))
                    story.append(Spacer(1, 5))
        elif s.startswith("### "):
            story.append(Paragraph(clean_p(s[4:]), h2_style))
        elif s.startswith("- ") or s.startswith("* "):
            story.append(Paragraph(f"&bull; {clean_p(s[2:])}", bullet_style))
        elif re.match(r"^\d+\.\s", s):
            story.append(Paragraph(clean_p(s), bullet_style))
        else:
            story.append(Paragraph(clean_p(s), body_style))

    flush_table()
    doc.build(story)
    print(f"Compiled PDF: {pdf_path}")


def generate_all_reports():
    build_markdown_documents()
    compile_docx("reports/RESEARCH_PAPER.md", "reports/RESEARCH_PAPER.docx", embed_figures=True)
    compile_pdf("reports/RESEARCH_PAPER.md", "reports/RESEARCH_PAPER.pdf", embed_figures=True)
    compile_docx("reports/EXECUTIVE_SUMMARY.md", "reports/EXECUTIVE_SUMMARY.docx", embed_figures=False)
    compile_pdf("reports/EXECUTIVE_SUMMARY.md", "reports/EXECUTIVE_SUMMARY.pdf", embed_figures=False)
    print("All Research Paper & Executive Summary deliverables compiled!")


if __name__ == "__main__":
    generate_all_reports()
