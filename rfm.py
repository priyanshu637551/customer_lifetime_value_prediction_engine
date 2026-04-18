import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────
df = pd.read_csv('Online Retail.csv', dtype={'CustomerID': str}, encoding='utf-8-sig')
print("Dataset loaded!")
print(f"Shape: {df.shape}")

# ── 2. CLEANING ──────────────────────────────────────────────
df = df.dropna(subset=['CustomerID'])
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
df['TotalPrice']  = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], dayfirst=True)
print(f"After cleaning: {df.shape}")

# ── 3. RFM CALCULATION ───────────────────────────────────────
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
print(f"Snapshot Date: {snapshot_date.date()}")

rfm = df.groupby('CustomerID').agg(
    Recency   = ('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
    Frequency = ('InvoiceNo',   'nunique'),
    Monetary  = ('TotalPrice',  'sum')
).reset_index()

# ── 4. RFM SCORING ───────────────────────────────────────────
rfm['R_Score'] = pd.qcut(rfm['Recency'], q=5, labels=[5,4,3,2,1]).astype(int)
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5]).astype(int)
rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'),  q=5, labels=[1,2,3,4,5]).astype(int)
rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']

# ── 5. SEGMENTATION ──────────────────────────────────────────
def segment_customer(row):
    r     = row['R_Score']
    score = row['RFM_Score']
    if r >= 4 and score >= 11:
        return 'Champions'
    elif r >= 3 and score >= 9:
        return 'Loyal Customers'
    elif r >= 4 and score >= 7:
        return 'Potential Loyalists'
    elif r >= 4:
        return 'Recent Customers'
    elif score >= 8:
        return 'At Risk'
    elif score >= 5:
        return 'Hibernating'
    else:
        return 'Lost'

rfm['Segment'] = rfm.apply(segment_customer, axis=1)
rfm['CustomerType'] = rfm['Frequency'].apply(
    lambda x: 'Repeat Customer' if x > 1 else 'One-Time Customer'
)

print("\nSegments:")
print(rfm['Segment'].value_counts())

# ── 6. VISUALIZATIONS ────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('CLV Project — RFM Analysis', fontsize=16, fontweight='bold')

seg_counts  = rfm['Segment'].value_counts()
seg_revenue = rfm.groupby('Segment')['Monetary'].sum()
seg_rev_pct = (seg_revenue / seg_revenue.sum() * 100).sort_values(ascending=False)

axes[0, 0].bar(seg_counts.index, seg_counts.values, color='steelblue')
axes[0, 0].set_title('Customer Count by Segment')
axes[0, 0].tick_params(axis='x', rotation=45)

axes[0, 1].barh(seg_rev_pct.index[::-1], seg_rev_pct.values[::-1], color='coral')
axes[0, 1].set_title('Revenue Share by Segment (%)')

axes[1, 0].hist(rfm['RFM_Score'], bins=13, color='mediumseagreen', edgecolor='white')
axes[1, 0].set_title('RFM Score Distribution')
axes[1, 0].set_xlabel('RFM Score (3–15)')

colors = {'Champions':'gold','Loyal Customers':'steelblue','At Risk':'red',
          'Hibernating':'gray','Lost':'black','Potential Loyalists':'green',
          'Recent Customers':'purple'}
for seg, grp in rfm.groupby('Segment'):
    axes[1, 1].scatter(grp['Recency'], grp['Monetary'],
                       label=seg, alpha=0.5, s=15,
                       color=colors.get(seg, 'blue'))
axes[1, 1].set_title('Recency vs Monetary by Segment')
axes[1, 1].set_xlabel('Recency (days)')
axes[1, 1].set_ylabel('Monetary (£)')
axes[1, 1].legend(fontsize=7)

plt.tight_layout()
plt.savefig('rfm_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved rfm_plots.png")

# ── 7. SAVE ──────────────────────────────────────────────────
rfm.to_csv('rfm_features.csv', index=False)
print("Saved rfm_features.csv — ready for modeling!")