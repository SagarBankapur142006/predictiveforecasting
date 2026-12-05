# Predictive Forecasting of Care Load & Placement Demand for the HHS Unaccompanied Children (UAC) Program

**Authors:** Machine Learning & Time-Series Research Team  
**Collaborating Organizations:** U.S. Department of Health and Human Services (HHS) & Unified Mentor  
**Domain:** Government Healthcare Operations, Child-Welfare Capacity Planning & Time-Series Machine Learning  
**Date:** December 2026  

---

## Abstract

The U.S. Department of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) Program operates in a high-uncertainty operational environment where border apprehensions, federal transfers, and sponsor placement velocities fluctuate rapidly. Reactive capacity planning exposes federal shelters to overcrowding, medical staff burnout, and prolonged child stays. This paper develops and validates a multi-horizon predictive forecasting framework that models both **active HHS Care Load** (`Children in HHS Care`) and **short-term Placement/Discharge Demand** (`Children discharged from HHS Care`). Using 720 operational reporting days reconstructed into a continuous 1075-day time series (2023-01-12 to 2025-12-21), we engineer lag, rolling-moment, flow-pressure (`Transfers - Discharges`), and calendar features, and systematically benchmark Baseline (Naive Persistence, 7-Day Moving Average), Statistical (**SARIMA**, **Holt-Winters Exponential Smoothing**), and Machine Learning (**Random Forest**, **Gradient Boosting**) models using strict walk-forward validation. On 90-day out-of-sample Care Load forecasting, **SARIMA** achieves **99.40%** accuracy (MAE = 13.74, RMSE = 17.10, 7-Day Horizon MAE = 13.56), providing up to **4 days** of surge lead time. For Placement Demand, **Random Forest** achieves an RMSE of 3.87 daily discharges (MAE = 3.38). A live Streamlit intelligence dashboard translates these predictions, 80%/95% confidence bands, and policy surge scenarios into proactive shelter and staffing decisions.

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

The operational dataset (`HHS_Unaccompanied_Alien_Children_Program.csv`) contains 1,170 rows in the raw export, of which 450 trailing rows are blank and **720 rows** represent valid daily government reporting records spanning **2023-01-12** through **2025-12-21**.

### 3.1 Schema & Operational Pipeline Roles
| Column Name | Clean Identifier | Pipeline Stage & Analytical Role | Observed Mean | Observed Range |
| :--- | :--- | :--- | :---: | :---: |
| `Date` | `date` | Daily reporting timestamp | — | 2023-01-12 to 2025-12-21 |
| `Children apprehended and placed in CBP custody*` | `cbp_apprehended` | Upstream border intake volume | 93.52 | 0 – 333 |
| `Children in CBP custody` | `cbp_custody` | Active CBP holding queue | 171.49 | 7 – 531 |
| `Children transferred out of CBP custody` | `cbp_transferred` | Daily inflow entering HHS shelters | 128.67 | 0 – 440 |
| `Children in HHS Care` | `hhs_care` | **Primary Target 1:** Active HHS care load | 6,062.7 | 1,972 – 11,516 |
| `Children discharged from HHS Care` | `hhs_discharged` | **Primary Target 2:** Placement demand | 182.7 | 0 – 505 |

### 3.2 Key EDA Insights
- **Reporting Cadence & Missing Days:** Operational reporting primarily occurs Sunday through Thursday (only 2 Friday reports across 3 years; Saturdays/holidays omitted), yielding 355 non-reporting calendar days out of 1075 total days.
- **Macro Regime Shift:** HHS care load peaked at **11,516** children in 2023–2024 before undergoing a sustained structural contraction to **2,484** by December 21, 2025, making strict chronological validation critical to avoid non-stationary leakage.
- **Flow Balance:** Mean daily net pressure (`cbp_transferred - hhs_discharged`) across the full horizon averaged **-54.76 children/day**, directly governing long-run accumulation or decompression of shelter census.

---

## 4. Analytical Methodology (Step-by-Step)

### 4.1 Step 1 – Time-Series Preparation & Decomposition
1. **Ingestion & Parsing:** Stripped 450 blank trailing rows, parsed `Date` into `datetime64`, and stripped thousands commas from `Children in HHS Care`.
2. **Daily Continuity & Missing-Day Imputation:** Reindexed onto a continuous daily calendar (`freq='D'`, 1075 days), tagged `is_observed` (1 for reported, 0 for missing), and applied time-based linear interpolation across weekends and federal holidays.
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
- **Baseline Models:** Naive Persistence ($\hat{y}_{t+h} = y_t$) and Recursive 7-Day Moving Average.
- **Statistical Models:** Seasonal ARIMA (`SARIMAX(1,1,1)(1,0,1,7)`) and Holt-Winters Damped Additive Exponential Smoothing (`seasonal_periods=7`).
- **Machine Learning Models:** Random Forest Regressor (180 trees, max depth 10) and Gradient Boosting Regressor (180 stages, learning rate 0.05) utilizing recursive multi-step rollout over all 40 engineered features.

---

## 5. Model Evaluation & KPI Results

### 5.1 Care Load Forecasting Performance (`Children in HHS Care`)
| model | family | MAE | RMSE | MAPE (%) | H1_MAE | H7_MAE | H14_MAE | H30_MAE | Forecast_Accuracy (%) | Surge_Lead_Time (Days) | Capacity_Breach_Prob (%) | Forecast_Stability_Index |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SARIMA | Statistical | 13.74 | 17.1 | 0.6 | 5.07 | 13.56 | 23.37 | 44.43 | 99.4 | 4 | 0.0 | 0.9956 |
| Naive Persistence | Baseline | 15.14 | 19.67 | 0.66 | 5.92 | 14.02 | 25.22 | 57.18 | 99.34 | 0 | 0.0 | 0.9946 |
| Random Forest | Machine Learning | 15.92 | 20.86 | 0.69 | 5.68 | 15.8 | 25.28 | 56.73 | 99.31 | 0 | 0.0 | 0.9942 |
| Gradient Boosting | Machine Learning | 18.13 | 24.0 | 0.8 | 14.08 | 29.08 | 28.84 | 42.88 | 99.21 | 2 | 0.0 | 0.9932 |
| Moving Average (7D) | Baseline | 25.25 | 28.04 | 1.09 | 19.44 | 23.92 | 35.42 | 67.48 | 98.9 | 0 | 0.0 | 0.9947 |
| Exponential Smoothing | Statistical | 31.54 | 35.7 | 1.37 | 17.71 | 53.94 | 73.82 | 99.29 | 98.63 | 0 | 0.0 | 0.9927 |

### 5.2 Placement / Discharge Demand Performance (`Children discharged from HHS Care`)
| model | family | MAE | RMSE | MAPE (%) | H1_MAE | H7_MAE | H14_MAE | H30_MAE | Forecast_Accuracy (%) | Surge_Lead_Time (Days) | Capacity_Breach_Prob (%) | Forecast_Stability_Index |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | Machine Learning | 3.38 | 3.87 | 39.77 | 4.29 | 3.69 | 3.5 | 3.49 | 66.71 | 2 | 0.0 | 0.8148 |
| SARIMA | Statistical | 3.47 | 4.15 | 38.88 | 3.67 | 3.83 | 3.44 | 3.59 | 65.8 | 0 | 0.0 | 0.7769 |
| Gradient Boosting | Machine Learning | 3.63 | 4.18 | 46.32 | 4.89 | 3.34 | 3.52 | 3.66 | 64.27 | 3 | 0.0 | 0.7963 |
| Moving Average (7D) | Baseline | 3.62 | 4.36 | 38.62 | 6.35 | 3.99 | 3.79 | 3.51 | 64.31 | 0 | 0.0 | 0.7616 |
| Exponential Smoothing | Statistical | 3.7 | 4.45 | 43.76 | 3.76 | 3.68 | 3.89 | 4.03 | 63.59 | 1 | 0.0 | 0.756 |
| Naive Persistence | Baseline | 4.1 | 4.85 | 46.73 | 4.75 | 3.92 | 3.63 | 3.67 | 59.63 | 0 | 0.0 | 0.7453 |

### 5.3 Comparative Findings
- **Care Load (`hhs_care`):** Because daily care census is a high-inertia stock variable driven by cumulative prior inventory, **SARIMA** achieves the lowest RMSE (**17.10** children) and **99.40%** accuracy, with a Forecast Stability Index of **0.9956**.
- **Placement Demand (`hhs_discharged`):** Daily discharges behave as a volatile weekday-dependent flow variable. **Random Forest** achieves the strongest out-of-sample RMSE (**3.87** discharges/day), demonstrating how statistical/ML weekly-seasonality capture outperforms naive persistence on multi-day horizons.
- **Horizon Error Dynamics:** Short-term 1-day and 7-day errors remain tightly bounded across top models, while 30-day MAE widens as forecast uncertainty compounds ($\propto \sqrt{h}$), reinforcing why 80% and 95% confidence bands are essential for capacity planning.

---

## 6. Forward Outlook & Strategic Recommendations

Using full historical calibration through 2025-12-21, the top model projects HHS Care Load at **2,542** children at Day 30 and **2,589** children at Day 60, alongside an average 30-day placement demand of **13.5** discharges/day.

### Actionable Recommendations for HHS Operations
1. **Deploy Automated 7-Day Net-Pressure Triggers:** Monitor rolling 7-day `cbp_transferred - hhs_discharged`. Whenever net pressure turns positive for 3+ consecutive days and the 95% upper CI crosses 85% of regional shelter beds, initiate surge staffing protocols.
2. **Align Caseworker Shifts with Weekly Seasonality:** Seasonal decomposition confirms strong weekday-vs-weekend discharge asymmetry. Expanding weekend sponsor-vetting and release processing reduces Monday backlog spikes and lowers overall length of stay.
3. **Adopt Dual-Model Production Ensemble:** Use **SARIMA** for short-term shelter census budgeting and **Random Forest** for daily sponsor-placement caseworker scheduling, refreshed daily via automated ingestion.
4. **Institutionalize Scenario Stress-Testing:** Regularly run the Streamlit dashboard's *High-Intake Surge (+25%)* simulation ahead of seasonal migration peaks to pre-contract temporary influx care facilities.

---

## 7. Conclusion

This project transforms the HHS UAC dataset from a retrospective ledger into a proactive predictive intelligence system. By combining continuous time-series cleaning, domain-grounded flow features (`Transfers - Discharges`), strict walk-forward validation, and multi-model confidence intervals, HHS decision-makers gain reliable advance visibility into both care load and placement demand—directly supporting safer shelter operations, reduced staff burnout, and faster child-sponsor unification.
