# End-to-End Customer Retention & CLV System 🚀

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![FastAPI](https://img.shields.io/badge/FastAPI-Deployed-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Status](https://img.shields.io/badge/Status-Production%20Ready-success)

> **Business Objective:** A full-stack AI system designed to identify high-value customers at risk of churning ("VIPs in Danger") and quantify their potential future value (CLV). It features a **Dual-Engine ML core**, a **Real-time API**, and a **Generative AI Dashboard** for automated retention strategy.

---

## 📖 Table of Contents
- [Project Overview](#-project-overview)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Installation & Usage](#-installation--usage)
- [Project Structure](#-project-structure)
- [Results & Business Impact](#-results--business-impact)
- [Future Improvements](#-future-improvements)

---

## 🧐 Project Overview
In non-contractual retail, traditional churn prediction fails because customers don't "cancel"—they simply drift away. This project solves two critical business problems:
1.  **Who is leaving?** (Churn Prediction via XGBoost)
2.  **Who is worth saving?** (CLV Prediction via Probabilistic Modeling)
3.  **How do we retain them?** (Automated Strategy via GenAI)

Using the **Online Retail II dataset**, this system processes transaction logs, engineers behavioral features, and deploys a live **"Retention Commander"** dashboard that allows marketing teams to query data using natural language.

---

## 🏗 System Architecture

The system is built on a **"Two-Engine" Core** wrapped in a **Deployment Layer**:

### 🧠 Engine 1: Risk (Churn Probability)
- **Algorithm:** XGBoost Classifier (Optimized via Optuna).
- **Definition of Churn:** Validated via **Inter-Purchase Time (IPT)** analysis (Threshold: >102 days).
- **Leakage Prevention:** Implements **"Time-Travel" Splitting** (Training on history, testing on future).
- **Optimization:** Automated hyperparameter tuning to maximize AUC (Current: 0.74+).

### 💰 Engine 2: Value (Probabilistic CLV)
- **Algorithm:** BG/NBD + Gamma-Gamma (Lifetimes Library).
- **Purpose:** Distinguishes between "One-time wonders" and "Loyal Whales" by modeling purchase frequency and monetary value independently.

### 🚀 Engine 3: Deployment (API & AI)
- **FastAPI Microservice:** Serves real-time churn risk scoring for external applications.
- **Streamlit Dashboard:** Interactive BI tool for non-technical stakeholders.
- **AI Agent:** Embedded **Google Gemini LLM** that analyzes customer segments and drafts personalized retention emails on demand.

---

## ✨ Key Features
* **Full-Stack ML Pipeline:** From raw ETL (`Pandas`) to Model Training (`XGBoost`) to Deployment (`FastAPI`).
* **Scientific Churn Definition:** Avoided arbitrary rules; used **Survival Analysis** to mathematically derive the churn threshold.
* **Hyperparameter Optimization:** Integrated **Optuna** to run 50+ trials, finding the mathematical optimum for model performance.
* **Explainable AI (XAI):** Integrated **SHAP** to reveal *why* a customer is flagged (e.g., "High Spend but Low Recency").
* **Generative AI Integration:** The dashboard includes a chatbot that reads business logic and drafts human-like retention strategies (e.g., "Draft an email for VIPs who haven't bought in 100 days").

---

## 🛠 Tech Stack
* **Core:** Python 3.10+, Pandas, NumPy
* **Machine Learning:** XGBoost, Scikit-Learn, Optuna
* **Probabilistic Modeling:** Lifetimes (BTYD models)
* **Explainability:** SHAP
* **Experiment Tracking:** MLflow
* **Deployment:** FastAPI, Uvicorn
* **Dashboard & AI:** Streamlit, Plotly, Google Generative AI (Gemini)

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

### 3. Run the Pipeline (End-to-End)

**Step A: Data Engineering & Modeling**
Run the full ETL and training pipeline (Cleaning -> Features -> Tuning -> Training).

```bash
python -m src.data_cleaning
python -m src.feature_engineering
python -m src.models.tune_churn_model  # Runs Optuna Optimization
python -m src.models.train_clv_model
python -m src.product_segmentation

```

**Step B: Launch the Dashboard (UI)**
Start the interactive application to view the "VIPs in Danger" list and talk to the AI.
*(Requires Google API Key)*

```bash
streamlit run src/dashboard.py

```

**Step C: Start the API (Headless)**
Launch the REST API to serve predictions.

```bash
uvicorn src.api:app --reload
# Test at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

```

---

## 📂 Project Structure

```text
retail_clv_system/
├── data/
│   ├── raw/                   # Original UCI Dataset
│   ├── processed/             # Parquet files (Features, Segmentation)
├── src/
│   ├── api.py                 # FastAPI Microservice
│   ├── dashboard.py           # Streamlit + Gemini AI App
│   ├── data_cleaning.py       # ETL Pipeline
│   ├── feature_engineering.py # RFM & Behavioral Features
│   ├── product_segmentation.py# Final Business Logic
│   ├── models/
│   │   ├── tune_churn_model.py  # Optuna Hyperparameter Tuning
│   │   ├── train_clv_model.py   # Lifetimes Training
├── models/                    # Saved model artifacts (.json)
├── requirements.txt           # Dependencies
└── README.md                  # You are here

```

---

## 📊 Results & Business Impact

### Model Performance (Risk Engine)

| Metric | Score | Context |
| --- | --- | --- |
| **Recall (Class 1)** | **76%** | Effectively catches 3 out of 4 churning customers. |
| **ROC-AUC** | **0.74** | Strong separation between classes after Optuna tuning. |

### Business Value (The "Money Slide")

The final segmentation logic identified **10 High-Priority Targets** out of 3,360 customers.

* **Segment:** `VIP in Danger`
* **Criteria:** High Future Value (Top 20% CLV) + High Churn Risk (>70%).
* **Potential Revenue at Risk:** ~£50,000+ (Est. CLV of top targets).
* **Action:** Immediate intervention via the Dashboard's AI Email Generator.

---

## 🔮 Future Improvements

* **Dockerization:** Containerize the API and Dashboard for cloud deployment (AWS/GCP).
* **CI/CD:** Implement GitHub Actions for automated model retraining on new data.
* **A/B Testing:** Design a real-world experiment to measure the lift of the AI-generated emails vs. generic ones.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

**Author:** Atharva Pargaonkar