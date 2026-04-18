import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from lifetimes import BetaGeoFitter

from lifetimes.utils import summary_data_from_transaction_data

#1. LOAD & CLEAN DATA 
df = pd.read_csv('Online Retail.csv', dtype={'CustomerID': str}, encoding='utf-8-sig')

df = df.dropna(subset=['CustomerID'])
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
df['TotalPrice']  = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], dayfirst=True)

print("Data loaded and cleaned!")

#2. CREATE LIFETIMES SUMMARY TABLE 
# This gives us: frequency, recency, T (customer age) per customer
# All measured in WEEKS
summary = summary_data_from_transaction_data(
    df,
    customer_id_col   = 'CustomerID',
    datetime_col      = 'InvoiceDate',
    monetary_value_col= 'TotalPrice',
    observation_period_end = df['InvoiceDate'].max(),
    freq='W'  # weekly
)

print("\nLifetimes Summary Table:")
print(summary.head(10))
print(f"\nShape: {summary.shape}")

# Quick explanation of columns:
# frequency     = number of repeat purchases (total - 1)
# recency       = weeks between first and last purchase
# T             = weeks since first purchase (customer age)
# monetary_value= avg order value

#3. FIT BG/NBD MODEL 
print("\nFitting BG/NBD model...")

bgf = BetaGeoFitter(penalizer_coef=0.5)
bgf.fit(
    summary['frequency'],
    summary['recency'],
    summary['T']
)

print("BG/NBD Model fitted!")
print(bgf)

#4. PREDICT FUTURE PURCHASES 
# Predict purchases in next 90 days (≈ 13 weeks)
t = 13  # weeks

summary['predicted_purchases_90d'] = bgf.conditional_expected_number_of_purchases_up_to_time(
    t,
    summary['frequency'],
    summary['recency'],
    summary['T']
)

# Probability customer is still alive (active)
summary['prob_alive'] = bgf.conditional_probability_alive(
    summary['frequency'],
    summary['recency'],
    summary['T']
)

print("\nPredictions added!")
print(summary[['frequency','recency','T','predicted_purchases_90d','prob_alive']].head(10).round(3))

#5. BUSINESS INSIGHTS 
print("\n=BG/NBD BUSINESS INSIGHTS =")

avg_prob_alive = summary['prob_alive'].mean()
high_value     = summary[summary['predicted_purchases_90d'] > 5]
low_prob       = summary[summary['prob_alive'] < 0.2]

print(f"  Avg probability customer is still active : {avg_prob_alive:.1%}")
print(f"  Customers likely to buy 5+ times (90d)   : {len(high_value):,}")
print(f"  Customers likely churned (prob alive <20%): {len(low_prob):,}")

# Top 10 customers most likely to purchase again
print("\nTop 10 Customers by Predicted Purchases (next 90 days):")
top_predicted = (
    summary[['predicted_purchases_90d', 'prob_alive']]
    .sort_values('predicted_purchases_90d', ascending=False)
    .head(10)
    .round(3)
)
print(top_predicted.to_string())

#6. VISUALIZATIONS 
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('CLV Project — BG/NBD Model', fontsize=16, fontweight='bold')

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('CLV Project — BG/NBD Model', fontsize=16, fontweight='bold')

# Plot 1: Distribution of predicted purchases
axes[0].hist(summary['predicted_purchases_90d'], bins=50, color='steelblue', edgecolor='white')
axes[0].set_title('Predicted Purchases (next 90 days)')
axes[0].set_xlabel('Predicted Purchases')
axes[0].set_ylabel('Number of Customers')

# Plot 2: Probability alive distribution
axes[1].hist(summary['prob_alive'], bins=50, color='mediumseagreen', edgecolor='white')
axes[1].set_title('Probability Customer Is Still Active')
axes[1].set_xlabel('Probability Alive')
axes[1].set_ylabel('Number of Customers')

# Plot 3: Frequency vs Predicted Purchases
axes[2].scatter(summary['frequency'], summary['predicted_purchases_90d'],
                alpha=0.3, s=10, color='coral')
axes[2].set_title('Frequency vs Predicted Purchases')
axes[2].set_xlabel('Historical Frequency')
axes[2].set_ylabel('Predicted Purchases (90d)')

plt.tight_layout()
plt.savefig('bgnbd_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved bgnbd_plots.png")

#7. SAVE 
summary.to_csv('bgnbd_features.csv')
print("Saved bgnbd_features.csv — needed for XGBoost!")

