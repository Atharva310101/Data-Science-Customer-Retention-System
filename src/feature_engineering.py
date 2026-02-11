import pandas as pd
import numpy as np
from pathlib import Path

# Define Paths
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_transactions.parquet"
FEATURE_STORE_PATH = BASE_DIR / "data" / "processed" / "customer_features_train.parquet"

def generate_features(snapshot_date_str="2011-09-01"):
    """
    Transforms transactions into a Customer-Level Feature Store.
    
    Split Strategy (Time Travel):
    - X (Features): Calculated using data BEFORE 2011-09-01
    - y (Target): Calculated using data AFTER 2011-09-01
    """
    print(f"Loading transactions... Snapshot Date: {snapshot_date_str}")
    df = pd.read_parquet(PROCESSED_DATA_PATH)
    
    # 1. Time Travel Split
    snapshot_date = pd.to_datetime(snapshot_date_str)
    
    # History (Jan 2010 - Aug 2011) -> Used to calculate features
    df_history = df[df['InvoiceDate'] < snapshot_date].copy()
    
    # Future (Sept 2011 - Dec 2011) -> Used to calculate target (Did they buy?)
    df_future = df[df['InvoiceDate'] >= snapshot_date].copy()

    print(f"History Rows: {len(df_history):,} | Future Rows: {len(df_future):,}")
    
    # 2. Feature Engineering (Aggregations)
    print("Aggregating customer history...")
    
    # Recency: Days since last purchase
    last_purchase = df_history.groupby('Customer ID')['InvoiceDate'].max()
    recency = (snapshot_date - last_purchase).dt.days
    
    # Frequency: Unique Invoices (Excluding returns to count 'visits')
    # Note: We filter out returns for the Frequency count to avoid double counting a return as a 'visit'
    frequency = df_history[~df_history['is_return']].groupby('Customer ID')['Invoice'].nunique()
    
    # Monetary: Total Spend (Sum of all value, including returns to get 'Net Value')
    monetary = df_history.groupby('Customer ID')['TotalAmount'].sum()
    
    # Tenure: Days since very first purchase
    first_purchase = df_history.groupby('Customer ID')['InvoiceDate'].min()
    tenure = (snapshot_date - first_purchase).dt.days
    
    # Behavioral: Return Rate
    total_qty = df_history.groupby('Customer ID')['Quantity'].sum()
    returned_qty = df_history[df_history['is_return']].groupby('Customer ID')['Quantity'].sum().abs()
    
    # Geographic: Is UK? (Based on your EDA)
    # We take the 'first' country they appear with
    country_series = df_history.groupby('Customer ID')['Country'].first()
    is_uk = (country_series == 'United Kingdom').astype(int)

    # 3. Consolidate Features
    features = pd.DataFrame({
        'Recency': recency,
        'Frequency': frequency,
        'Monetary': monetary,
        'Tenure': tenure,
        'Total_Qty': total_qty,
        'Returned_Qty': returned_qty,
        'is_uk': is_uk
    })
    
    # Handle NaN (Customers who exist but have 0 frequency in history due to strict filtering)
    features = features.fillna(0)
    
    # Feature: Return Rate (Ratio)
    # Avoid division by zero by replacing 0 with 1 in denominator
    features['Return_Rate'] = features['Returned_Qty'] / features['Total_Qty'].replace(0, 1)
    
    # Feature: Average Basket Value
    features['Avg_Basket_Value'] = features['Monetary'] / features['Frequency'].replace(0, 1)

    # 4. Create Target Variable (The "Truth")
    # Rule: If they bought ANYTHING in the future window, they are 'Active' (0).
    # If they bought NOTHING, they are 'Churned' (1).
    
    active_customers = df_future['Customer ID'].unique()
    
    # isin() returns True if they ARE in the future (Active)
    # We want 1 for Churn, so we invert it with ~
    features['is_churned'] = ~features.index.isin(active_customers)
    features['is_churned'] = features['is_churned'].astype(int)
    
    # 5. Sanity Check
    print("\n--- Feature Store Statistics ---")
    print(f"Total Customers: {len(features)}")
    print(f"Churn Rate (Target Mean): {features['is_churned'].mean():.2%}")
    print("Sample Features:")
    print(features[['Recency', 'Frequency', 'Monetary', 'is_uk', 'is_churned']].head())

    # 6. Save
    print(f"\nSaving to {FEATURE_STORE_PATH}...")
    features.to_parquet(FEATURE_STORE_PATH)
    print("Success.")

if __name__ == "__main__":
    generate_features()