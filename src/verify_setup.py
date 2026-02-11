import pandas as pd
import os

# Define path
file_path = os.path.join("data", "raw", "online_retail_II.csv")

print(f"Checking for file at: {file_path}")

try:
    # Attempt to load the CSV
    # Note: The original UCI CSV sometimes has encoding issues, so we add 'ISO-8859-1'
    df = pd.read_csv(file_path, encoding="ISO-8859-1")
    
    print("\nSUCCESS! Data loaded successfully.")
    print(f"Dataset Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    
except FileNotFoundError:
    print("\nERROR: File not found. Check that 'online_retail_II.csv' is inside 'data/raw/'.")
except Exception as e:
    print(f"\nERROR: An issue occurred: {e}")