# ============================================================
# CLV Project — Day 7: Interactive Plotly Dashboard
# ============================================================

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────
df = pd.read_csv('clv_segmented.csv', dtype={'CustomerID': str})
print("✅ Data loaded!")
print(f"Shape: {df.shape}")

# ── 2. KPI SUMMARY ───────────────────────────────────────────
total_customers  = len(df)
total_revenue    = df['Monetary'].sum()
total_pred_clv   = df['Predicted_CLV'].sum()
avg_clv          = df['Predicted_CLV'].mean()
high_clv_count   = (df['CLV_Tier'] == 'High').sum()

print("\n========== DASHBOARD KPIs ==========")
print(f"  Total Customers     : {total_customers:,}")
print(f"  Total Revenue       : £{total_revenue:,.2f}")
print(f"  Total Predicted CLV : £{total_pred_clv:,.2f}")
print(f"  Avg Predicted CLV   : £{avg_clv:,.2f}")
print(f"  High CLV Customers  : {high_clv_count:,}")
print("=====================================")

# ── 3. BUILD DASHBOARD ───────────────────────────────────────
fig = make_subplots(
    rows=3, cols=2,
    subplot_titles=(
        'Revenue by RFM Segment',
        'Predicted CLV Distribution',
        'Recency vs Predicted CLV',
        'Customer Count by CLV Tier',
        'Top 15 Customers by Predicted CLV',
        'Avg CLV by Cluster'
    ),
    specs=[
        [{'type': 'xy'},  {'type': 'xy'}],
        [{'type': 'xy'},  {'type': 'domain'}],  # domain = pie chart
        [{'type': 'xy'},  {'type': 'xy'}]
    ],
    vertical_spacing  = 0.12,
    horizontal_spacing= 0.1
)

# ── Plot 1: Revenue by RFM Segment (bar) ─────────────────────
seg_rev = df.groupby('Segment')['Monetary'].sum().sort_values(ascending=False).reset_index()
fig.add_trace(
    go.Bar(x=seg_rev['Segment'], y=seg_rev['Monetary'],
           marker_color='steelblue', name='Revenue by Segment'),
    row=1, col=1
)

# ── Plot 2: Predicted CLV Distribution (histogram) ───────────
fig.add_trace(
    go.Histogram(x=df['Predicted_CLV'], nbinsx=50,
                 marker_color='coral', name='CLV Distribution'),
    row=1, col=2
)

# ── Plot 3: Recency vs Predicted CLV (scatter) ───────────────
colors_map = {'High': 'gold', 'Medium': 'steelblue', 'Low': 'lightgray'}
for tier in df['CLV_Tier'].unique():
    subset = df[df['CLV_Tier'] == tier]
    fig.add_trace(
        go.Scatter(
            x=subset['Recency'], y=subset['Predicted_CLV'],
            mode='markers',
            marker=dict(size=4, opacity=0.5, color=colors_map.get(tier, 'blue')),
            name=f'{tier} CLV'
        ),
        row=2, col=1
    )

# ── Plot 4: Customer Count by CLV Tier (pie) ─────────────────
tier_counts = df['CLV_Tier'].value_counts().reset_index()
fig.add_trace(
    go.Pie(labels=tier_counts['CLV_Tier'], values=tier_counts['count'],
           hole=0.4, name='CLV Tiers'),
    row=2, col=2
)

# ── Plot 5: Top 15 Customers by Predicted CLV (bar) ──────────
top15 = df.nlargest(15, 'Predicted_CLV')[['CustomerID', 'Predicted_CLV']]
fig.add_trace(
    go.Bar(x=top15['CustomerID'], y=top15['Predicted_CLV'],
           marker_color='mediumseagreen', name='Top 15 Customers'),
    row=3, col=1
)

# ── Plot 6: Avg CLV by Cluster (bar) ─────────────────────────
cluster_clv = df.groupby('Cluster_Label')['Predicted_CLV'].mean().sort_values(ascending=False).reset_index()
fig.add_trace(
    go.Bar(x=cluster_clv['Cluster_Label'], y=cluster_clv['Predicted_CLV'],
           marker_color='mediumpurple', name='Avg CLV by Cluster'),
    row=3, col=2
)

# ── 4. LAYOUT ────────────────────────────────────────────────
fig.update_layout(
    title_text = '🏆 Customer Lifetime Value Dashboard',
    title_font = dict(size=20),
    height     = 1100,
    showlegend = True,
    template   = 'plotly_dark',
    paper_bgcolor = '#1e1e2e',
    plot_bgcolor  = '#1e1e2e',
    font          = dict(color='white')
)

# ── 5. SAVE ──────────────────────────────────────────────────
fig.write_html('clv_dashboard.html')
print("\n✅ Saved clv_dashboard.html")
print("   Open this file in your browser to see the full interactive dashboard!")

# Also save static image
#fig.write_image('clv_dashboard.png') if True else None
