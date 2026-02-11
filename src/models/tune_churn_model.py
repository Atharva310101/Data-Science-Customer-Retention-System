import pandas as pd
import xgboost as xgb
import optuna
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURE_STORE_PATH = BASE_DIR / "data" / "processed" / "customer_features_train.parquet"
MODEL_SAVE_PATH = BASE_DIR / "models" / "churn_xgb_optimized.json"

def objective(trial):
    # 1. Load Data
    df = pd.read_parquet(FEATURE_STORE_PATH)
    X = df.drop(columns=['is_churned'])
    y = df['is_churned']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 2. Suggest Hyperparameters
    param = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'booster': 'gbtree',
        'lambda': trial.suggest_float('lambda', 1e-8, 1.0, log=True),
        'alpha': trial.suggest_float('alpha', 1e-8, 1.0, log=True),
        'max_depth': trial.suggest_int('max_depth', 1, 9),
        'eta': trial.suggest_float('eta', 0.01, 0.3),
        'gamma': trial.suggest_float('gamma', 1e-8, 1.0, log=True),
        'grow_policy': trial.suggest_categorical('grow_policy', ['depthwise', 'lossguide']),
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 5.0) # Critical for imbalance
    }

    # 3. Train Model
    model = xgb.XGBClassifier(**param)
    model.fit(X_train, y_train)
    
    # 4. Evaluate
    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    return auc

def run_optimization():
    print("Starting Optuna Optimization...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=50) # Run 50 experiments

    print("\n--- Best Trial ---")
    print(f"Value (AUC): {study.best_value:.4f}")
    print("Params: ")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    # Train Final Model with Best Params
    print("\nTraining Final Model with Best Params...")
    best_params = study.best_params
    
    df = pd.read_parquet(FEATURE_STORE_PATH)
    X = df.drop(columns=['is_churned'])
    y = df['is_churned']
    
    final_model = xgb.XGBClassifier(**best_params)
    final_model.fit(X, y) # Train on full dataset for production
    
    # Save
    final_model.save_model(MODEL_SAVE_PATH)
    print(f"Optimized Model saved to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    run_optimization()