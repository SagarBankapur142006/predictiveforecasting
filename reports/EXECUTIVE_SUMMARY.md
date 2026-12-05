# Executive Summary for Government Stakeholders
## Predictive Forecasting of Care Load & Placement Demand — HHS UAC Program

**Prepared For:** U.S. Department of Health and Human Services (HHS) Leadership & Program Planners  
**Program:** Unaccompanied Alien Children (UAC) Care & Placement Operations  
**Prepared By:** Unified Mentor Machine Learning Team  
**Date:** December 2026  

---

### Purpose & Strategic Value
Federal child-welfare operations cannot rely solely on backward-looking census reports during sudden shifts in border transfers. This initiative establishes an **AI-powered early-warning and capacity forecasting platform** built on 720 operational reporting days (2023-01-12 to 2025-12-21, interpolated to 1075 continuous calendar days).

### Headline Operational Findings
- **Current Baseline (as of 2025-12-21):** Active HHS Care Load stands at **2,484** children (down from a historical peak of **11,516**), with an average daily discharge pace of **182.7** children/day across the multi-year record.
- **Care Load Forecast Accuracy:** Out-of-sample 90-day walk-forward validation confirms that **SARIMA** predicts HHS Care Load with **99.40%** accuracy (MAE: **13.7** children, 7-day horizon MAE: **13.6**).
- **Placement Demand Forecasting:** **Random Forest** forecasts daily sponsor discharges with an RMSE of **3.87** children/day, capturing strong weekday release cycles.
- **Advance Surge Warning:** The net flow indicator (`Transfers - Discharges`) paired with predictive thresholds delivers **4 days of advance lead time** before sustained shelter growth.
- **30–60 Day Forward Outlook:** Baseline projections place HHS Care Load near **2,542** children in 30 days and **2,589** children in 60 days, with ~**13.5** daily placements required to maintain equilibrium.

### Immediate Policy & Resource Recommendations
| Priority | Operational Action | Expected Child-Welfare Impact |
| :---: | :--- | :--- |
| **1** | **Activate 95% Confidence Band Thresholds** | Trigger overflow bed contracting whenever the 95% upper forecast crosses regional shelter capacity, preventing overcrowding. |
| **2** | **Bridge Weekend Placement Bottlenecks** | Expand Friday–Sunday sponsor verification shifts to smooth weekly seasonality and shorten average child length of stay. |
| **3** | **Track Daily Net Flow Imbalance** | Monitor 7-day rolling `CBP Transfers - HHS Discharges` as an early-warning indicator for medical and caseworker surge deployment. |
| **4** | **Run Pre-Season Surge Drills** | Use the live Streamlit *Scenario Comparison View* to test +25% border intake spikes against accelerated placement capacity. |
