import pandas as pd
import numpy as np
from lifetimes import BetaGeoFitter, GammaGammaFitter
from lifetimes.utils import summary_data_from_transaction_data
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
TRANSACTIONS_PATH = BASE_DIR / "data" / "processed" / "cleaned_transactions.parquet"
CLV_PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "clv_predictions.parquet"

def train_clv_model():
    print("Loading Transactions...")
    df = pd.read_parquet(TRANSACTIONS_PATH)
    
    # 1. Prepare Data
    print("Transforming data for Probabilistic Models...")
    
    # Summary: frequency, recency, T, monetary_value
    summary = summary_data_from_transaction_data(
        df,
        'Customer ID',
        'InvoiceDate',
        monetary_value_col='TotalAmount',
        observation_period_end='2011-12-09'
    )
    
    # 2. Filter for Gamma-Gamma Validity (CRITICAL FIX)
    # Gamma-Gamma requires:
    # A) Frequency > 0 (At least 1 repeat purchase to calculate variance)
    # B) Monetary Value > 0 (Cannot model negative spenders)
    
    df_clv = summary[summary['frequency'] > 0]
    
    # Identify and drop "Net Negative" customers
    n_negative = len(df_clv[df_clv['monetary_value'] <= 0])
    if n_negative > 0:
        print(f"Dropping {n_negative} customers with negative/zero average spend.")
        df_clv = df_clv[df_clv['monetary_value'] > 0]
    
    print(f"Modeling CLV for {len(df_clv)} valid repeat customers.")
    
    # 3. Train BG/NBD (Frequency Model)
    print("Training BG/NBD (Frequency Model)...")
    bgf = BetaGeoFitter(penalizer_coef=0.01)
    bgf.fit(df_clv['frequency'], df_clv['recency'], df_clv['T'])
    
    # 4. Train Gamma-Gamma (Monetary Model)
    print("Training Gamma-Gamma (Monetary Model)...")
    
    # Check correlation (Should be low for model validity)
    corr = df_clv[['frequency', 'monetary_value']].corr().iloc[0,1]
    print(f"Frequency-Monetary Correlation: {corr:.4f}")
    
    ggf = GammaGammaFitter(penalizer_coef=0.01)
    ggf.fit(df_clv['frequency'], df_clv['monetary_value'])
    
    # 5. Predict CLV
    print("Predicting CLV for next 90 days...")
    
    # Calculate expected CLV
    # time=3 (3 months), discount_rate=0.01 (1% monthly)
    pred_clv = ggf.customer_lifetime_value(
        bgf, 
        df_clv['frequency'],
        df_clv['recency'],
        df_clv['T'],
        df_clv['monetary_value'],
        time=3,  # months
        freq='D',
        discount_rate=0.01
    )
    
    df_clv['predicted_clv_3m'] = pred_clv
    
    # 6. Save
    final_df = df_clv.reset_index()
    print("\n--- Top 5 High Value Customers (Future 3 Months) ---")
    print(final_df.sort_values('predicted_clv_3m', ascending=False).head(5)[['Customer ID', 'predicted_clv_3m']])
    
    final_df.to_parquet(CLV_PREDICTIONS_PATH)
    print(f"\nPredictions saved to {CLV_PREDICTIONS_PATH}")

if __name__ == "__main__":
    train_clv_model()