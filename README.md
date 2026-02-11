# End-to-End Customer Retention & CLV System 🚀

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-Optimized-green)
![Lifetimes](https://img.shields.io/badge/Stats-Probabilistic%20Modeling-orange)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success)

> **Business Objective:** A full-stack AI system designed to move beyond simple churn prediction. It identifies **who** is leaving, **how much** they are worth, **why** they behave that way, and **which** marketing actions will actually retain them.

---

## 📖 Table of Contents
- [Project Overview](#-project-overview)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Installation & Usage](#-installation--usage)
- [Project Structure](#-project-structure)
- [Results & Business Impact](#-results--business-impact)

---

## 🧐 Project Overview
Traditional churn models fail because they only answer "Who is leaving?". They don't tell you if the customer is worth saving or if they are even persuadable.

This system solves the **Retention Trilemma**:
1.  **Risk:** Who is leaving? (XGBoost Classification)
2.  **Value:** Who is worth saving? (Gamma-Gamma CLV)
3.  **Action:** Who will respond to marketing? (Uplift Modeling)

Using the **Online Retail II dataset**, this system processes transaction logs, engineers behavioral features, and deploys a live **"Retention Commander"** dashboard for marketing teams.

---

## 🏗 System Architecture

The system is built on a **"Four-Engine" Core**:

### 🧠 Engine 1: Risk (Churn Probability)
- **Algorithm:** XGBoost Classifier (Optimized via Optuna).
- **Technique:** "Time-Travel" Splitting to prevent data leakage.
- **Metric:** Validated a **102-day churn threshold** via Survival Analysis (Kaplan-Meier).

### 💰 Engine 2: Value (Probabilistic CLV)
- **Algorithm:** BG/NBD + Gamma-Gamma (Lifetimes Library).
- **Purpose:** Distinguishes between "One-time wonders" and "Loyal Whales" by modeling purchase frequency and monetary value independently.

### 🧬 Engine 3: Segmentation (Unsupervised Learning)
- **Algorithm:** K-Means Clustering on Log-Transformed Behavioral Data.
- **Output:** Identifies 5 distinct personas (e.g., "Champions", "Freshmen", "Hibernating").

### 🎯 Engine 4: Strategy (Causal Inference)
- **Algorithm:** T-Learner (Uplift Modeling).
- **Purpose:** Predicts the **Incremental Impact** of marketing.
- **Targeting:** Isolates "Persuadables" (High Uplift) from "Sure Things" and "Lost Causes" to maximize ROI.

---

## ✨ Key Features
* **Production-Grade Pipeline:** Modular `src` layout with separate data engineering, modeling, and product logic.
* **Hyperparameter Optimization:** Integrated **Optuna** to automatically find the mathematical optimum for model performance.
* **Explainable AI (XAI):** Integrated **SHAP** to reveal *why* a customer is flagged.
* **Generative AI Agent:** The dashboard includes a **Google Gemini** chatbot that reads the business context and drafts personalized retention emails on demand.
* **Executive Dashboard:** A High-Fidelity Streamlit UI featuring Sunburst charts, Causal Matrices, and Dark Mode design.

---

## 🛠 Tech Stack
* **Core:** Python 3.10+, Pandas, NumPy
* **Machine Learning:** XGBoost, Scikit-Learn, Optuna, Lifetimes
* **Causal Inference:** Uplift Modeling (T-Learner approach)
* **Deployment:** FastAPI, Uvicorn
* **Dashboard:** Streamlit, Plotly Express, Google Generative AI

---

## 💻 Installation & Usage

### 1. Clone the Repository
```bash
git clone [https://github.com/yourusername/retail_clv_system.git](https://github.com/yourusername/retail_clv_system.git)
cd retail_clv_system

```

### 2. Set up Environment

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

```

### 3. Run the Full Pipeline

Run the ETL, Training, and Segmentation steps in order:

```bash
# A. Clean & Feature Engineer
python -m src.data_cleaning
python -m src.feature_engineering

# B. Train Models (Risk, Value, Uplift, Clusters)
python -m src.models.tune_churn_model  # Optimizes XGBoost
python -m src.models.train_clv_model   # Trains CLV
python -m src.models.customer_clustering # Generates Personas
python -m src.models.uplift_modeling     # Generates Causal Scores

# C. Generate Final Action Matrix
python -m src.product_segmentation

```

### 4. Launch the Dashboard

Start the "Retention Commander" UI (Requires Google API Key for AI features).

```bash
streamlit run src/dashboard.py

```

---

## 📂 Project Structure

```text
retail_clv_system/
├── data/
│   ├── processed/             # Parquet files (Features, Segmentation, Clusters)
├── src/
│   ├── api.py                 # FastAPI Microservice
│   ├── dashboard.py           # Streamlit + Gemini AI App
│   ├── product_segmentation.py# Final Logic Merger
│   ├── models/
│   │   ├── tune_churn_model.py    # XGBoost + Optuna
│   │   ├── train_clv_model.py     # Probabilistic CLV
│   │   ├── customer_clustering.py # K-Means Personas
│   │   ├── uplift_modeling.py     # Causal Inference
├── models/                    # Saved model artifacts (.json)
├── requirements.txt           # Dependencies
└── README.md                  # You are here

```

---

## 📊 Results & Business Impact

### Model Performance

| Metric | Score | Context |
| --- | --- | --- |
| **Recall (Churn)** | **76%** | Effectively catches 3 out of 4 churning customers. |
| **ROC-AUC** | **0.74** | Strong separation between classes after Optuna tuning. |
| **Uplift Score** | **+33%** | Top quartile of customers show 33% higher conversion probability when targeted. |

### Business Value

The system replaced a "Spray and Pray" email strategy with a **Causal Targeting Strategy**:

* **Target:** 893 "Persuadable" Customers (High Uplift).
* **Avoid:** "Sure Things" (Low Uplift) and "Sleeping Dogs" (Negative Uplift).
* **Estimated Incremental Revenue:** **£15,000+ per campaign** (conservative estimate based on CLV).

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

**Author:** Atharva Pargaonkar