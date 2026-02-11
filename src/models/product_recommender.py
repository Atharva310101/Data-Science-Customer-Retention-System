import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from pathlib import Path
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore', category=DeprecationWarning)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
CSV_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.csv"
RULES_PATH = BASE_DIR / "data" / "processed" / "product_association_rules.csv"

def generate_association_rules():
    print("🚀 Starting Global Product Association Mining...")
    
    if not CSV_PATH.exists():
        print(f"❌ Error: File not found at {CSV_PATH}")
        return

    # 1. Load Data
    print("   [1/5] Loading Raw Data...")
    try:
        df = pd.read_csv(CSV_PATH, encoding="ISO-8859-1")
    except UnicodeDecodeError:
        df = pd.read_csv(CSV_PATH, encoding="utf-8")
        
    # 2. Clean Data
    print("   [2/5] Cleaning Transaction Log...")
    df['Invoice'] = df['Invoice'].astype(str)
    df = df[~df['Invoice'].str.contains('C')]
    df = df.dropna(subset=['Customer ID', 'Description'])
    df['Description'] = df['Description'].str.strip()

    # 3. Create Basket
    print("   [3/5] Building Global Market Basket...")
    basket = (df.groupby(['Invoice', 'Description'])['Quantity']
              .sum().unstack().reset_index().fillna(0)
              .set_index('Invoice'))

    # 4. Encode
    print("   [4/5] Encoding & Optimizing...")
    def encode_units(x):
        return x >= 1

    basket_sets = basket.map(encode_units)
    if 'POSTAGE' in basket_sets.columns:
        basket_sets.drop('POSTAGE', inplace=True, axis=1)

    # 5. Run Apriori
    print("   [5/5] Running Apriori Algorithm...")
    frequent_itemsets = apriori(basket_sets, min_support=0.02, use_colnames=True)
    
    if frequent_itemsets.empty:
        print("⚠️ No frequent patterns found.")
        return

    # Generate Rules
    print("         Generating Rules...")
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
    rules = rules.sort_values(['confidence', 'lift'], ascending=[False, False])
    
    # --- CRITICAL FIX: CLEAN THE FROZENSET MESS ---
    # Convert "frozenset({'Teacup'})" -> "Teacup"
    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
    
    # Save
    rules.head(100).to_csv(RULES_PATH, index=False)
    print(f"✅ SUCCESS! Saved Top 100 Global Rules to {RULES_PATH}")
    
    # Preview
    top_rule = rules.iloc[0]
    print(f"IF buying '{top_rule['antecedents']}' -> THEN {top_rule['confidence']:.1%} chance of '{top_rule['consequents']}'")

if __name__ == "__main__":
    generate_association_rules()