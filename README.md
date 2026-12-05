# Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)

**Collaborating Organizations:** U.S. Department of Health and Human Services (HHS) & Unified Mentor  
**Domain:** Government Healthcare Operations, Child-Welfare Capacity Planning & Time-Series Machine Learning  

---

## Project Overview

The HHS Unaccompanied Alien Children (UAC) Program operates in a high-uncertainty environment where rapid changes in border activity and sponsor placements directly affect shelter capacity, medical staffing, and length of stay. This project implements an end-to-end predictive time-series and machine learning forecasting platform to project:
1. **Short- & Medium-Term Care Load:** `Children in HHS Care`
2. **Short-Term Placement / Discharge Demand:** `Children discharged from HHS Care`
3. **Net Intake Pressure & Early-Warning Capacity Alerts:** `Transfers − Discharges`

---

## Analytical Methodology

- **Time-Series Preparation:** Parsed `HHS_Unaccompanied_Alien_Children_Program.csv` (720 reported days spanning Jan 12, 2023 – Dec 21, 2025), reindexed to 1,075 continuous daily calendar observations with time-based linear interpolation, observation masks, and additive weekly seasonal decomposition (`period=7`).
- **Feature Engineering:** Engineered 40+ leakage-free predictors including lags (`t-1`, `t-7`, `t-14`), 7-day and 14-day rolling means & variances, flow-based signals (`net_pressure = Transfers - Discharges`), and calendar/holiday encodings.
- **Validation Strategy:** Strict chronological holdout (90 days) with rolling 7-day walk-forward validation and multi-horizon error evaluation (`1D`, `7D`, `14D`, `30D`).
- **Models Benchmarked:**
  - *Baseline:* Naive Persistence, 7-Day Moving Average
  - *Statistical:* SARIMA `(1,1,1)(1,0,1,7)`, Holt-Winters Exponential Smoothing
  - *Machine Learning:* Random Forest Regressor, Gradient Boosting Regressor

---

## Repository Structure

```text
├── app.py                                      # Live Streamlit Forecasting Dashboard
├── requirements.txt                            # Python dependencies
├── HHS_Unaccompanied_Alien_Children_Program.csv# Raw HHS UAC daily dataset
├── generate_reports.py                         # Generates Research Paper & Executive Summary (.md, .docx, .pdf)
├── src/
│   ├── data_preparation.py                     # Time-series cleaning, interpolation, decomposition & feature engineering
│   └── model_training.py                       # Walk-forward validation, 6-model benchmark, KPIs & 60-day forecasts
├── data/                                       # Processed series, evaluation KPIs & 60-day forecast tables
├── models/                                     # Trained ML bundles & model metadata
└── reports/
    ├── RESEARCH_PAPER.pdf                      # Full Technical Research Paper (PDF)
    ├── RESEARCH_PAPER.docx / .md               # Research Paper (Word / Markdown)
    ├── EXECUTIVE_SUMMARY.pdf                   # Executive Summary for HHS Government Stakeholders (PDF)
    └── figures/                                # Decomposition, validation, horizon error, CI & feature importance plots
```

---

## Running Locally

```bash
pip install -r requirements.txt
python -m src.model_training
python generate_reports.py
streamlit run app.py
```
