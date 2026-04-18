import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ── 1. LOAD DATA 
df = pd.read_csv('clv_predictions.csv', dtype={'CustomerID': str})
print("✅ Data loaded!")
print(f"Shape: {df.shape}")
print(df.head())

# ── 2. SELECT FEATURES FOR CLUSTERING 
cluster_features = [
    'Recency', 'Frequency', 'Monetary',
    'predicted_purchases_90d', 'prob_alive', 'Predicted_CLV'
]

X = df[cluster_features].copy()
X = X.fillna(X.median()) 

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\n✅ Features scaled!")

# ── 3. FIND OPTIMAL K (Elbow Method)
print("\n⏳ Finding optimal number of clusters...")

inertias    = []
silhouettes = []
k_range     = range(2, 9)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouettes.append(silhouette_score(X_scaled, kmeans.labels_))
    print(f"  k={k} | Inertia: {kmeans.inertia_:,.0f} | Silhouette: {silhouette_score(X_scaled, kmeans.labels_):.3f}")

best_k = k_range[np.argmax(silhouettes)]
print(f"\n✅ Best K = {best_k} (highest silhouette score)")

# ── 4. FIT FINAL MODEL ───────────────────────────────────────
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)
print(f"\n✅ Clusters assigned!")
print(df['Cluster'].value_counts().sort_index())

# ── 5. LABEL CLUSTERS 
cluster_summary = df.groupby('Cluster')[cluster_features].mean().round(2)
print("\n🔍 Cluster Profiles:")
print(cluster_summary)

# Auto-label based on Predicted_CLV rank
clv_rank = cluster_summary['Predicted_CLV'].rank(ascending=False).astype(int)
label_map = {
    cluster: f"Tier {rank} — " + (
        "VIP Customers"       if rank == 1 else
        "Loyal Mid-Tier"      if rank == 2 else
        "Occasional Buyers"   if rank == 3 else
        f"Segment {rank}"
    )
    for cluster, rank in clv_rank.items()
}

df['Cluster_Label'] = df['Cluster'].map(label_map)
print("\n✅ Cluster Labels:")
print(df['Cluster_Label'].value_counts())

# ── 6. BUSINESS SUMMARY PER CLUSTER ─────────────────────────
print("\n========== CLUSTER BUSINESS SUMMARY ==========")
biz_summary = df.groupby('Cluster_Label').agg(
    Customers       = ('CustomerID',            'count'),
    Avg_CLV         = ('Predicted_CLV',         'mean'),
    Total_CLV       = ('Predicted_CLV',         'sum'),
    Avg_Frequency   = ('Frequency',             'mean'),
    Avg_Recency     = ('Recency',               'mean'),
    Avg_Prob_Alive  = ('prob_alive',            'mean')
).round(2).sort_values('Avg_CLV', ascending=False)
print(biz_summary.to_string())

# ── 7. VISUALIZATIONS ────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('CLV Project — K-Means Segmentation', fontsize=16, fontweight='bold')

colors = ['steelblue', 'coral', 'mediumseagreen', 'mediumpurple', 'gold']

# Plot 1: Elbow Curve
axes[0, 0].plot(list(k_range), inertias, marker='o', color='steelblue')
axes[0, 0].axvline(x=best_k, color='red', linestyle='--', label=f'Best K={best_k}')
axes[0, 0].set_title('Elbow Curve')
axes[0, 0].set_xlabel('Number of Clusters (K)')
axes[0, 0].set_ylabel('Inertia')
axes[0, 0].legend()

# Plot 2: Silhouette Scores
axes[0, 1].plot(list(k_range), silhouettes, marker='o', color='coral')
axes[0, 1].axvline(x=best_k, color='red', linestyle='--', label=f'Best K={best_k}')
axes[0, 1].set_title('Silhouette Scores')
axes[0, 1].set_xlabel('Number of Clusters (K)')
axes[0, 1].set_ylabel('Silhouette Score')
axes[0, 1].legend()

# Plot 3: Cluster sizes
cluster_counts = df['Cluster_Label'].value_counts()
axes[1, 0].bar(range(len(cluster_counts)), cluster_counts.values,
               color=colors[:len(cluster_counts)])
axes[1, 0].set_xticks(range(len(cluster_counts)))
axes[1, 0].set_xticklabels(cluster_counts.index, rotation=30, ha='right', fontsize=8)
axes[1, 0].set_title('Customer Count per Cluster')
axes[1, 0].set_ylabel('Count')

# Plot 4: Recency vs CLV coloured by cluster
for i, (label, grp) in enumerate(df.groupby('Cluster_Label')):
    axes[1, 1].scatter(grp['Recency'], grp['Predicted_CLV'],
                       label=label, alpha=0.5, s=15,
                       color=colors[i % len(colors)])
axes[1, 1].set_title('Recency vs Predicted CLV by Cluster')
axes[1, 1].set_xlabel('Recency (days)')
axes[1, 1].set_ylabel('Predicted CLV (£)')
axes[1, 1].legend(fontsize=7)

plt.tight_layout()
plt.savefig('segmentation_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved segmentation_plots.png")

# ── 8. SAVE ──────────────────────────────────────────────────
df.to_csv('clv_segmented.csv', index=False)
print("✅ Saved clv_segmented.csv — needed for dashboard!")

print("\n========== INTERVIEW TALKING POINT ==========")
top_cluster = biz_summary.index[0]
top_clv     = biz_summary['Avg_CLV'].iloc[0]
top_count   = biz_summary['Customers'].iloc[0]
print(f"  'Using K-Means clustering I identified {top_count} VIP customers")
print(f"   with avg predicted CLV of £{top_clv:,.0f} — these are the")
print(f"   customers the business should prioritize for retention.'")
print("=" * 46)