import pandas as pd
import xgboost as xgb
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_STORE_PATH = BASE_DIR / "data" / "processed" / "customer_features_train.parquet"
CLV_PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "clv_predictions.parquet"
MODEL_PATH = BASE_DIR / "models" / "churn_xgb_v1.json"
FINAL_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "final_customer_segmentation.csv"

def generate_segmentation():
    print("Loading data artifacts...")
    
    # 1. Load Features (X)
    features = pd.read_parquet(FEATURE_STORE_PATH)
    
    # 2. Load Churn Model & Predict
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    
    # Predict Probability of Churn (Class 1)
    # We use the full dataset (History) to score everyone "as of today"
    X = features.drop(columns=['is_churned'])
    churn_probs = model.predict_proba(X)[:, 1]
    
    features['churn_probability'] = churn_probs
    
    # 3. Load CLV Predictions
    clv_df = pd.read_parquet(CLV_PREDICTIONS_PATH)
    # CLV file has 'Customer ID' as a column, features has it as Index. Let's align.
    clv_df = clv_df.set_index('Customer ID')
    
    # 4. Merge Risk + Value
    # Use 'left' join: We prioritize customers we have Risk scores for.
    # (Some customers might be missing from CLV if they had 0 variance, etc.)
    final_df = features.join(clv_df[['predicted_clv_3m']], how='left')
    
    # Fill missing CLV with 0 (Safe assumption for low-data customers)
    final_df['predicted_clv_3m'] = final_df['predicted_clv_3m'].fillna(0)
    
    print(f"Merged Data Shape: {final_df.shape}")
    
    # 5. Define Segments (The Business Logic)
    # These thresholds would typically come from Finance/Marketing
    
    # Value Segments
    # High Value = Top 20% of CLV
    high_value_thresh = final_df['predicted_clv_3m'].quantile(0.8)
    
    # Risk Segments
    # High Risk = > 70% Probability
    # Low Risk = < 30% Probability
    
    def assign_segment(row):
        is_high_value = row['predicted_clv_3m'] > high_value_thresh
        prob = row['churn_probability']
        
        if is_high_value:
            if prob > 0.7:
                return "🚨 VIP in Danger"  # High Value + High Risk (ACTION PRIORITY #1)
            elif prob < 0.3:
                return "💎 Loyal VIP"      # High Value + Low Risk (Upsell)
            else:
                return "🟡 VIP Watchlist"  # High Value + Mid Risk
        else:
            if prob > 0.7:
                return "🔻 Lost Cause"     # Low Value + High Risk (Ignore)
            elif prob < 0.3:
                return "🌱 Potential Loyalist" # Low Value + Low Risk (Nurture)
            else:
                return "⚪ General"
                
    final_df['Customer_Segment'] = final_df.apply(assign_segment, axis=1)
    
    # 6. Save Final Product
    output_cols = ['churn_probability', 'predicted_clv_3m', 'Customer_Segment', 'Recency', 'Monetary']
    final_df[output_cols].to_csv(FINAL_OUTPUT_PATH)
    
    print("\n--- Final Customer Segmentation Sample ---")
    print(final_df['Customer_Segment'].value_counts())
    print(f"\nSaved to {FINAL_OUTPUT_PATH}")
    print("PROJECT COMPLETE.")

if __name__ == "__main__":
    generate_segmentation()