# 🚦 NYC Traffic Volume Prediction Engine

![Dashboard Preview](dashboard-preview.png)

A comprehensive End-to-End Machine Learning project predicting urban traffic volumes across New York City's five boroughs. This repository contains the data pipelines, model training notebooks, and a premium interactive frontend dashboard.

## 🚀 Project Overview

Urban traffic congestion costs billions annually. This project aims to accurately predict 15-minute vehicular volumes at specific NYC road segments using a combination of temporal, spatial, and meteorological features. 

The project pipeline successfully:
1. **Scrapes** historical Automated Traffic Volume Counts from the Socrata NYC Open Data API.
2. **Fuses** the traffic data with historical daily weather profiles (temperature, precipitation, wind speed) from the Open-Meteo API.
3. **Engineers** powerful features including cyclic hourly encoding, peak hour flags, and one-hot geographic representations.
4. **Trains** and evaluates four competing supervised machine learning algorithms.
5. **Deploys** the results into a high-fidelity, interactive glassmorphic web dashboard with an embedded 3D Spline experience.

## 🏆 Model Performance (Leaderboard)

| Rank | Architecture | Validation R² | Status |
|------|-------------|---------------|--------|
| **1st** | **XGBoost (Winner)** | **0.88** | 🥇 Best overall fit & peak handling |
| 2nd | Random Forest | 0.82 | 🥈 Strong non-linear modeling |
| 3rd | K-Nearest Neighbors (k=5) | 0.63 | 🥉 Spatial locality baseline |
| 4th | Linear Regression | 0.47 | Underfits extreme volume peaks |

## 📂 Repository Structure

- `scrape_traffic_data.py`: The robust Python pipeline responsible for fetching, cleaning, merging, and engineering the 271K+ rows of Socrata and Open-Meteo data into a 25-feature ML-ready dataset.
- `report.md`: Detailed literature review, exploratory data analysis findings, and preprocessing methodology.
- `future_plan.ipynb` / `final_edition.ipynb`: Jupyter notebooks containing the model training, cross-validation, and feature importance analysis.
- `dashboard/`: A complete, dependency-free vanilla HTML/JS/CSS frontend dashboard. Features a live UI inference engine simulating the trained XGBoost model and a comprehensive visualization of the project's data architecture.

## 💻 Running the Dashboard Locally

No complex node-modules, bundlers, or frameworks required!
1. Clone this repository.
2. Open the `dashboard/` folder in VS Code.
3. Use the **Live Server** extension to launch `index.html`.
4. Interact with the Live Predictor, toggle between the 4 models, and explore the 3D Spline interactive hero background.

## 📊 Core Features & Insights

* **271,797** total sensor records processed.
* **25** engineered features for model input.
* Completely **Open Data** driven.
* Beautiful, responsive UI built with **custom CSS variables & glassmorphism**.
* Live inference simulator that demonstrates how time of day, weather impacts, and borough geography scientifically alter urban activity levels.

---
*Developed by Mohamed Gad — April 2026*
