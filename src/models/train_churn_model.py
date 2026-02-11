import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import mlflow
import mlflow.xgboost
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURE_STORE_PATH = BASE_DIR / "data" / "processed" / "customer_features_train.parquet"
MODEL_SAVE_PATH = BASE_DIR / "models" / "churn_xgb_v1.json"

def train_churn_model():
    # 1. Load Data
    print("Loading Feature Store...")
    df = pd.read_parquet(FEATURE_STORE_PATH)
    
    # Define Features (X) and Target (y)
    # We drop 'is_churned' (target) and structural columns like 'Customer ID' (index)
    X = df.drop(columns=['is_churned'])
    y = df['is_churned']
    
    # 2. Split Data (80% Train, 20% Test)
    # We split *Customers*, not transactions. This ensures no leakage.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training on {len(X_train)} customers, Testing on {len(X_test)} customers.")

    # 3. Setup MLflow Tracking
    mlflow.set_experiment("Churn_Prediction_Retail")
    
    with mlflow.start_run():
        # 4. Initialize XGBoost
        # scale_pos_weight: Helps if classes are slightly imbalanced (Total / Positive)
        # 40% Churn -> ratio is roughly 1.5. A value of 1.0 is fine, but 1.5 makes it aggressive on recall.
        params = {
            "objective": "binary:logistic",
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": 1.5, 
            "random_state": 42
        }
        
        # Log params
        mlflow.log_params(params)
        
        # 5. Train Model
        print("Training XGBoost...")
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train)
        
        # 6. Evaluate
        print("Evaluating...")
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        auc = roc_auc_score(y_test, y_prob)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        print("\n--- Model Performance ---")
        print(f"AUC Score: {auc:.4f}")
        print("Classification Report:")
        print(pd.DataFrame(report).transpose())
        
        # Log Metrics
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("precision_1", report['1']['precision'])
        mlflow.log_metric("recall_1", report['1']['recall'])
        mlflow.log_metric("f1_1", report['1']['f1-score'])
        
        # 7. Save Model
        # Create models directory if not exists
        MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(MODEL_SAVE_PATH)
        mlflow.xgboost.log_model(model, "churn_xgb_model")
        print(f"\nModel saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_churn_model()