import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURE_STORE_PATH = BASE_DIR / "data" / "processed" / "customer_features_train.parquet"
CLUSTERS_PATH = BASE_DIR / "data" / "processed" / "customer_clusters.parquet"

def run_clustering():
    print("Loading Data for Clustering...")
    df = pd.read_parquet(FEATURE_STORE_PATH)
    
    # 1. Select Features for Clustering
    # We use behavioral features, not just volume
    features_col = ['Recency', 'Frequency', 'Monetary', 'Return_Rate', 'Avg_Basket_Value', 'Tenure']
    X = df[features_col].copy()
    
    # 2. Log Transformation (Skewed Data)
    # Monetary and Frequency are usually highly skewed (pareto), so we log transform
    for col in ['Frequency', 'Monetary', 'Avg_Basket_Value']:
        # Handle 0 or negative values before log
        X[col] = np.log1p(X[col].clip(lower=0))
        
    # 3. Scaling (K-Means requires scaled data)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 4. Find Optimal K (Elbow Method & Silhouette)
    print("Determining Optimal Clusters (k)...")
    sil_scores = []
    k_range = range(2, 7) # Test 2 to 6 clusters
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        sil_scores.append(score)
        print(f"k={k}, Silhouette Score={score:.4f}")
        
    # Pick best K automatically
    best_k = k_range[np.argmax(sil_scores)]
    print(f"\n✅ Best k found: {best_k}")
    
    # 5. Train Final Clustering Model
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # 6. Analyze Clusters (The "Persona" step)
    # We group by Cluster and look at the mean of original (unscaled) features
    cluster_summary = df.groupby('Cluster')[features_col].mean().reset_index()
    print("\n--- Cluster Personas ---")
    print(cluster_summary)
    
    # 7. Name the Clusters (Heuristic Naming)
    # This logic naturally depends on your specific data, but let's try to auto-tag
    def name_cluster(row):
        # We can adjust these thresholds based on the print output above
        if row['Monetary'] > df['Monetary'].quantile(0.8):
            return "👑 Whales"
        elif row['Recency'] > df['Recency'].quantile(0.8):
            return "💤 Dormant"
        elif row['Frequency'] > df['Frequency'].quantile(0.8):
            return "🔄 Loyal Regulars"
        elif row['Return_Rate'] > df['Return_Rate'].quantile(0.8):
            return "↩️ Serial Returners"
        else:
            return "🛒 Casual Shoppers"

    # Note: A real implementation would map the specific Cluster ID to the name manually after inspection
    # For now, we save the IDs and summary for the dashboard
    
    # Save
    df[['Cluster']].to_parquet(CLUSTERS_PATH)
    print(f"\nClusters saved to {CLUSTERS_PATH}")
    
    # Visualization (Optional: save plot)
    plt.figure(figsize=(10,6))
    sns.scatterplot(data=df, x='Recency', y='Frequency', hue='Cluster', palette='viridis')
    plt.title("Customer Segments (Recency vs Frequency)")
    plt.yscale('log')
    plt.show()

if __name__ == "__main__":
    run_clustering()