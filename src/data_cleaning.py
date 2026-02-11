import pandas as pd
from pathlib import Path

# Define paths relative to the project root
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_transactions.parquet"

def load_and_clean_data():
    """
    Loads raw CSV, removes duplicates, handles returns, and saves to Parquet.
    """
    print(f"Loading data from: {RAW_DATA_PATH}")
    
    # 1. Load Data
    try:
        df = pd.read_csv(RAW_DATA_PATH, encoding="ISO-8859-1")
    except FileNotFoundError:
        print("ERROR: File not found. Please check the path.")
        return

    print(f"Initial Shape: {df.shape}")

    # 2. Drop Duplicates (CRITICAL FIX)
    # The UCI dataset is known to have duplicate entries.
    before_dedup = df.shape[0]
    df = df.drop_duplicates()
    after_dedup = df.shape[0]
    print(f"Removed {before_dedup - after_dedup} duplicate rows.")

    # 3. Drop missing Customer IDs
    df = df.dropna(subset=['Customer ID'])
    
    # 4. Type Conversion
    df['Customer ID'] = df['Customer ID'].astype(int)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    # 5. Tag Returns
    # Returns start with 'C' in the Invoice field
    df['is_return'] = df['Invoice'].astype(str).str.startswith('C')
    
    # 6. Filter Noise (Price > 0 AND Quantity is not 0)
    df = df[(df['Price'] > 0) & (df['Quantity'] != 0)]
    
    # 7. Calculate Total Amount
    # Note: Returns will have negative Quantity, so TotalAmount will be negative.
    # This is correct for Net Revenue calculations.
    df['TotalAmount'] = df['Quantity'] * df['Price']
    
    # 8. Save
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving cleaned data to: {PROCESSED_DATA_PATH}")
    df.to_parquet(PROCESSED_DATA_PATH)
    
    print("Success! Data cleaning complete.")
    print(f"Final Shape: {df.shape}")
    print(df.head())

if __name__ == "__main__":
    load_and_clean_data()