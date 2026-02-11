from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import xgboost as xgb
import pandas as pd
from pathlib import Path

# Initialize App
app = FastAPI(title="Customer Retention API", version="1.0")

# Load Model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_xgb_optimized.json"

model = xgb.XGBClassifier()
try:
    model.load_model(MODEL_PATH)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# Define Input Schema (Data Validation)
class CustomerData(BaseModel):
    Recency: float
    Frequency: float
    Monetary: float
    Tenure: float
    Total_Qty: float
    Returned_Qty: float
    is_uk: int

@app.get("/")
def health_check():
    return {"status": "healthy", "model_version": "v1_optimized"}

@app.post("/predict")
def predict_churn(data: CustomerData):
    # Convert input to DataFrame
    input_df = pd.DataFrame([data.dict()])
    
    # Feature Engineering (Recreate the ratios on the fly)
    # We must match the exact feature engineering from training
    input_df['Return_Rate'] = input_df['Returned_Qty'] / (input_df['Total_Qty'].replace(0, 1))
    input_df['Avg_Basket_Value'] = input_df['Monetary'] / (input_df['Frequency'].replace(0, 1))
    
    # Ensure column order matches training EXACTLY
    required_cols = ['Recency', 'Frequency', 'Monetary', 'Tenure', 
                     'Total_Qty', 'Returned_Qty', 'is_uk', 
                     'Return_Rate', 'Avg_Basket_Value']
    
    # Reorder columns
    input_df = input_df[required_cols]
    
    # Predict
    try:
        prob = float(model.predict_proba(input_df)[:, 1][0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    # Business Logic
    risk_level = "Low"
    if prob > 0.7:
        risk_level = "High"
    elif prob > 0.3:
        risk_level = "Medium"
        
    return {
        "churn_probability": round(prob, 4),
        "risk_level": risk_level,
        "action": "Immediate Intervention" if risk_level == "High" else "Monitor"
    }

# To run: uvicorn src.api:app --reload