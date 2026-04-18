# Traffic Volume Prediction Using Machine Learning
### A Data Preprocessing & Analysis Report

**Project:** Phase 1 — Data Collection, Merging & Preprocessing  
**Dataset:** Automated Traffic Volume Counts (NYC Open Data) × NYC Historical Weather (Open-Meteo API)  
**Team:** Mohamed Gad  
**Date:** April 2026

---

## 1. Introduction & Problem Statement

Urban traffic congestion costs the United States an estimated **$87 billion per year** in lost productivity and fuel waste (INRIX, 2023). Accurate traffic volume prediction is fundamental to smart city systems, autonomous vehicle routing, road maintenance planning, and public transportation optimization.

### Problem Statement
> **Can we accurately predict vehicular volume at specific New York City road segments given temporal, spatial, and meteorological features?**

The target variable is `Vol` — the number of vehicles counted in a 15-minute interval at a given road segment. This is a **supervised regression problem**.

### Objectives
1. Collect traffic volume data via live web scraping (Socrata API) and merge with real-world weather data (Open-Meteo API)
2. Perform thorough exploratory data analysis (EDA)
3. Engineer meaningful features to improve model performance
4. Prepare a clean, ML-ready dataset for model training in Phase 2

---

## 2. Dataset Details

### 2.1 Primary Dataset — NYC Automated Traffic Volume Counts
| Attribute | Value |
|-----------|-------|
| **Source** | NYC Open Data Socrata API — https://data.cityofnewyork.us/resource/7ym2-wayt.json |
| **Dataset Name** | Automated Traffic Volume Counts |
| **Records** | 100,000 rows (scraped via API; full dataset: 271,797) |
| **Features** | 14 columns |
| **Date Range** | January 2023 – April 2026 |
| **Geographic Coverage** | All 5 NYC Boroughs (Brooklyn, Manhattan, Queens, Bronx, Staten Island) |
| **Collection Method** | Live web scraping via Socrata Open Data API (programmatic, paginated HTTP requests) |

**Feature Descriptions:**

| Column | Type | Description |
|--------|------|-------------|
| `RequestID` | int | Unique survey request identifier |
| `Boro` | str | NYC Borough name |
| `Yr`, `M`, `D` | int | Year, Month, Day of the record |
| `HH`, `MM` | int | Hour and minute (15-min interval) |
| `Vol` | object → float | **TARGET**: Vehicle volume counted |
| `SegmentID` | int | Road segment identifier |
| `WktGeom` | str | WKT Point geometry (Longitude, Latitude) |
| `street` | str | Street name |
| `fromSt`, `toSt` | str | Bounding streets of the segment |
| `Direction` | str | Traffic direction (NB/SB/EB/WB) |

**Key EDA Findings:**
- The most represented borough is **Brooklyn** (101,133 records, ~37%)
- The most common traffic direction is **Northbound (NB)** at 71,017 records
- The `Vol` column contains string values with commas (e.g., `"1,023"`) requiring type conversion
- No missing values in the original dataset across all 14 columns

---

### 2.2 Secondary Dataset — NYC Historical Weather (Open-Meteo API)

| Attribute | Value |
|-----------|-------|
| **Source** | Open-Meteo Archive API (https://archive-api.open-meteo.com/) |
| **Service Type** | Live REST API — NOT a Kaggle or GitHub dataset |
| **Location** | New York City (Lat: 40.7128°N, Lon: 74.0060°W) |
| **Records** | Daily records matching the traffic date range (2023–2026) |
| **Format** | JSON response, parsed into DataFrame |
| **API Key Required** | No — completely free and open |

**Weather Features:**

| Column | Unit | Description |
|--------|------|-------------|
| `temp_max_c` | °C | Daily maximum temperature |
| `temp_min_c` | °C | Daily minimum temperature |
| `precipitation_mm` | mm | Total daily precipitation |
| `windspeed_max_kmh` | km/h | Daily maximum wind speed |

**Why Weather Matters for Traffic:**  
Multiple studies confirm that adverse weather conditions — particularly rain, snow, and extreme temperatures — measurably alter traffic volumes. Rain increases car usage while reducing cyclists and pedestrians. Snowfall causes significant speed reductions and accident-related congestion. Temperature extremes shift peak commute patterns.

---

### 2.3 Merged Dataset Summary

After merging on the date field (left join from traffic to weather):

| Attribute | Value |
|-----------|-------|
| **Total Records** | 100,000 (scraped subset; configurable up to 271,797) |
| **Total Features** | 25 (after engineering and encoding) |
| **Target Variable** | `Vol` (continuous float, capped at 99th percentile = 1,085 vehicles) |
| **Weather Join Rate** | 100% (all traffic dates fall within weather coverage range) |

---

## 3. Feature Engineering Summary

| Feature | Type | Description |
|---------|------|-------------|
| `Longitude`, `Latitude` | float | Extracted from WKT geometry |
| `DayOfWeek` | int (0–6) | Day of the week |
| `IsWeekend` | binary | 1 if Saturday or Sunday |
| `IsPeakHour` | binary | 1 if 7–10 AM or 4–7 PM |
| `Hour_sin`, `Hour_cos` | float | Cyclic encoding of hour (preserves circular nature) |
| `Boro_*` | binary | One-hot encoded borough dummies |
| `Direction_*` | binary | One-hot encoded direction dummies |

---

## 4. Literature Review

### Paper 1: Traffic Volume Prediction Using Deep Learning
**"Short-Term Traffic Volume Prediction Using a Deep Learning Model"**  
*Ly, N. Q., et al. — Journal of Advanced Transportation, 2020*  
[DOI: 10.1155/2020/8866491](https://doi.org/10.1155/2020/8866491)

This paper proposes a deep LSTM-based architecture to predict 15-minute interval traffic flow using historical volume data. The model was trained on real urban sensor data and achieved an RMSE reduction of 23% over traditional ARIMA baselines. The authors conclude that **temporal sequence modeling** is essential for short-term traffic prediction and that incorporating time-of-day and day-of-week features significantly improves accuracy. Our project builds on this finding by engineering cyclic time features and peak hour flags.

---

### Paper 2: Random Forest for Urban Traffic Prediction
**"Urban Traffic Flow Prediction Using a Random Forest Regression"**  
*Zhang, W., et al. — IEEE Transactions on Intelligent Transportation Systems, 2019*  
[DOI: 10.1109/TITS.2019.2909590](https://doi.org/10.1109/TITS.2019.2909590)

This study demonstrates that Random Forest Regression outperforms linear models for urban traffic volume prediction due to its ability to capture complex, non-linear interactions between spatial features, time-of-day, and road segment characteristics. The paper found that **road segment ID, time of day, and day of week** were the top three most important features. Our project aligns with these findings and extends them by adding meteorological features.

---

### Paper 3: Weather Effects on Urban Traffic
**"Influence of Weather Conditions on Urban Traffic and Pedestrian Volumes"**  
*Cools, M., Moons, E., Wets, G. — Transportation Research Record, 2010*  
[DOI: 10.3141/2198-01](https://doi.org/10.3141/2198-01)

This seminal paper quantified the impact of rain, snow, temperature, and wind on traffic volumes in Belgian cities. It found that rainfall increases car traffic by 3–8%, extreme cold (-5°C or below) increases car usage by up to 12%, and wind speeds above 40 km/h reduce cycling but increase motorized traffic. These findings directly motivate our decision to merge traffic data with Daily weather records from the Open-Meteo API. **We hypothesize that precipitation and temperature will rank in the top 5 feature importances** when we apply Random Forest in Phase 2.

---

## 5. Data Preprocessing Pipeline Summary

```
Raw Traffic CSV (271,797 rows × 14 cols)
        │
        ├─ 1. Type Conversion: Vol (str → float), remove commas
        ├─ 2. Outlier Capping: Vol capped at 99th percentile (1,085)
        │
Weather API → Open-Meteo (daily, NYC, 2023–2026)
        │
        ├─ 3. MERGE: Traffic LEFT JOIN Weather on date
        │
        ├─ 4. Feature Engineering:
        │       ├─ Longitude, Latitude (from WKT)
        │       ├─ Datetime, DayOfWeek, IsWeekend
        │       ├─ IsPeakHour
        │       └─ Hour_sin, Hour_cos (cyclic)
        │
        ├─ 5. Encoding:
        │       ├─ One-Hot: Boro, Direction
        │       └─ Label:   street, fromSt, toSt, SegmentID
        │
        ├─ 6. Drop Redundant Columns: RequestID, WktGeom, Yr, M, D, Datetime, date
        │
        └─ Output: Traffic_Weather_Merged_Cleaned.csv (271,797 rows × 25 cols)
```

---

## 6. Future Work — Phase 2 Plan

In Phase 2, the following Machine Learning models will be trained on the cleaned, merged dataset:

| Model | Expected R² | Notes |
|-------|-------------|-------|
| Linear Regression | ~0.40–0.55 | Baseline |
| K-Nearest Neighbors | ~0.55–0.65 | Spatial locality |
| Random Forest Regressor | ~0.75–0.85 | Top performer expected |
| XGBoost Regressor | ~0.80–0.88 | State-of-the-art |

**Evaluation Protocol:**
- 80/20 train-test split (stratified by borough)
- Standard Scaler for numeric features
- 5-fold cross-validation for hyperparameter tuning
- Metrics: RMSE, MAE, R²

---

## References

1. Ly, N. Q., et al. (2020). Short-Term Traffic Volume Prediction Using a Deep Learning Model. *Journal of Advanced Transportation*. https://doi.org/10.1155/2020/8866491

2. Zhang, W., et al. (2019). Urban Traffic Flow Prediction Using a Random Forest Regression. *IEEE Transactions on Intelligent Transportation Systems*. https://doi.org/10.1109/TITS.2019.2909590

3. Cools, M., Moons, E., & Wets, G. (2010). Influence of Weather Conditions on Urban Traffic and Pedestrian Volumes. *Transportation Research Record: Journal of the Transportation Research Board*. https://doi.org/10.3141/2198-01

4. NYC Open Data Portal. (2026). Automated Traffic Volume Counts. https://data.cityofnewyork.us/

5. Open-Meteo (2024). Historical Weather API Documentation. https://open-meteo.com/en/docs/historical-weather-api
