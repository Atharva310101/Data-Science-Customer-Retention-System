import pandas as pd
import xgboost as xgb
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_STORE_PATH = BASE_DIR / "data" / "processed" / "customer_features_train.parquet"
CLV_PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "clv_predictions.parquet"
CLUSTERS_PATH = BASE_DIR / "data" / "processed" / "customer_clusters.parquet" # NEW
UPLIFT_PATH = BASE_DIR / "data" / "processed" / "uplift_scores.parquet"       # NEW

# Use the OPTIMIZED model now
MODEL_PATH = BASE_DIR / "models" / "churn_xgb_optimized.json" 
FINAL_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "final_customer_segmentation.csv"

def generate_segmentation():
    print("Loading data artifacts...")
    
    # 1. Load Features (X)
    features = pd.read_parquet(FEATURE_STORE_PATH)
    
    # 2. Load Churn Model & Predict
    model = xgb.XGBClassifier()
    try:
        model.load_model(MODEL_PATH)
        print(f"✅ Loaded optimized model from {MODEL_PATH}")
    except:
        print("⚠️ Optimized model not found, falling back to v1...")
        model.load_model(BASE_DIR / "models" / "churn_xgb_v1.json")
    
    # Predict Probability of Churn (Class 1)
    X = features.drop(columns=['is_churned'])
    churn_probs = model.predict_proba(X)[:, 1]
    
    features['churn_probability'] = churn_probs
    
    # 3. Load CLV Predictions
    clv_df = pd.read_parquet(CLV_PREDICTIONS_PATH)
    if 'Customer ID' in clv_df.columns:
        clv_df = clv_df.set_index('Customer ID')
    
    # 4. Merge Everything (The "360 View")
    print("Merging Risk, Value, Persona, and Uplift data...")
    
    # Start with features
    final_df = features.copy()
    
    # Join CLV
    final_df = final_df.join(clv_df[['predicted_clv_3m']], how='left')
    final_df['predicted_clv_3m'] = final_df['predicted_clv_3m'].fillna(0)
    
    # Join Clusters (Personas)
    if CLUSTERS_PATH.exists():
        clusters = pd.read_parquet(CLUSTERS_PATH)
        final_df = final_df.join(clusters, how='left')
        print("✅ Clusters merged.")
    else:
        print("⚠️ Cluster file not found. Skipping.")
        final_df['Cluster'] = -1

    # Join Uplift Scores (Persuadability)
    if UPLIFT_PATH.exists():
        uplift = pd.read_parquet(UPLIFT_PATH)
        final_df = final_df.join(uplift, how='left')
        print("✅ Uplift scores merged.")
    else:
        print("⚠️ Uplift file not found. Skipping.")
        final_df['uplift_score'] = 0.0

    print(f"Merged Data Shape: {final_df.shape}")
    
    # 5. Define Segments (Business Logic)
    high_value_thresh = final_df['predicted_clv_3m'].quantile(0.8)
    
    def assign_segment(row):
        is_high_value = row['predicted_clv_3m'] > high_value_thresh
        prob = row['churn_probability']
        
        if is_high_value:
            if prob > 0.7:
                return "🚨 VIP in Danger"  # Action Priority #1
            elif prob < 0.3:
                return "💎 Loyal VIP"      # Upsell
            else:
                return "🟡 VIP Watchlist"  # Monitor
        else:
            if prob > 0.7:
                return "🔻 Lost Cause"     # Ignore
            elif prob < 0.3:
                return "🌱 Potential Loyalist" # Nurture
            else:
                return "⚪ General"
                
    final_df['Customer_Segment'] = final_df.apply(assign_segment, axis=1)
    
    # 6. Save Final Product
    # We include ALL intelligence columns now
    output_cols = [
        'churn_probability', 
        'predicted_clv_3m', 
        'Customer_Segment', 
        'Recency', 
        'Monetary',
        'Cluster',        # NEW
        'uplift_score'    # NEW
    ]
    
    # Ensure index (Customer ID) is saved as a column
    final_df[output_cols].to_csv(FINAL_OUTPUT_PATH)
    
    print("\n--- Final Customer Segmentation Sample ---")
    print(final_df['Customer_Segment'].value_counts())
    print(f"\nSaved to {FINAL_OUTPUT_PATH}")
    print("PROJECT COMPLETE.")

if __name__ == "__main__":
    generate_segmentation()