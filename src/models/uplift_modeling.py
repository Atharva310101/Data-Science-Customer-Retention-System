import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURE_STORE_PATH = BASE_DIR / "data" / "processed" / "customer_features_train.parquet"
UPLIFT_PATH = BASE_DIR / "data" / "processed" / "uplift_scores.parquet"

def train_uplift_model():
    print("Loading Data for Uplift Modeling...")
    df = pd.read_parquet(FEATURE_STORE_PATH)
    
    # 1. Synthetic Experiment Generation
    # Since we lack real campaign data, we simulate a past experiment to demonstrate the METHODOLOGY.
    np.random.seed(42)
    
    # Assign random treatment (0 = No Email, 1 = Email Sent)
    df['treatment'] = np.random.binomial(1, 0.5, size=len(df))
    
    # Simulate the "Effect": 
    # Let's say the email converts 'High Recency' customers better than others (The "Nudge" theory)
    # We artificially lower churn probability (increase buy probability) for treated users with high recency
    # This gives the model a signal to find.
    
    # Current target: is_churned (1 = Bad). 
    # We want to predict Conversion (1 = Good). So let's flip it.
    df['is_active'] = 1 - df['is_churned']
    
    # Add synthetic lift
    # If treated AND Recency > 50, increase probability of being active
    lift_mask = (df['treatment'] == 1) & (df['Recency'] > 50)
    # We flip some 'Churned' to 'Active' to simulate successful marketing
    # Randomly flip 30% of the target group
    flip_indices = df[lift_mask].sample(frac=0.3, random_state=42).index
    df.loc[flip_indices, 'is_active'] = 1
    
    print(f"Simulated Treatment Group: {df['treatment'].sum()} customers")
    
    # 2. T-Learner Approach (Two-Model)
    # Model A: Control Group (Treatment = 0)
    # Model B: Treatment Group (Treatment = 1)
    
    features = ['Recency', 'Frequency', 'Monetary', 'Tenure', 'Return_Rate']
    
    # Split Data
    control_df = df[df['treatment'] == 0]
    treat_df = df[df['treatment'] == 1]
    
    print("Training Control Model...")
    model_control = xgb.XGBClassifier(random_state=42)
    model_control.fit(control_df[features], control_df['is_active'])
    
    print("Training Treatment Model...")
    model_treat = xgb.XGBClassifier(random_state=42)
    model_treat.fit(treat_df[features], treat_df['is_active'])
    
    # 3. Predict Uplift (CATE)
    # Uplift = P(Buy|Treat) - P(Buy|Control)
    
    # We score EVERYONE with BOTH models
    prob_control = model_control.predict_proba(df[features])[:, 1]
    prob_treat = model_treat.predict_proba(df[features])[:, 1]
    
    df['uplift_score'] = prob_treat - prob_control
    
    # 4. Segmentation by Uplift
    # "Persuadables": High positive uplift (The email works!)
    # "Sleeping Dogs": Negative uplift (The email annoyed them - rare in this simple sim)
    # "Lost Causes": Low scores in both.
    # "Sure Things": High scores in both.
    
    print("\n--- Uplift Score Summary ---")
    print(df['uplift_score'].describe())
    
    # Save
    output = df[['uplift_score']]
    output.to_parquet(UPLIFT_PATH)
    print(f"\nUplift Scores saved to {UPLIFT_PATH}")

if __name__ == "__main__":
    train_uplift_model()