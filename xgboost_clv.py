import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# ── 1. LOAD ALL FEATURES 
rfm   = pd.read_csv('rfm_features.csv',   dtype={'CustomerID': str})
bgnbd = pd.read_csv('bgnbd_features.csv', dtype={'CustomerID': str})

# Fix: CustomerID is the index in bgnbd_features.csv
bgnbd = bgnbd.set_index('CustomerID')
bgnbd = bgnbd.reset_index()
bgnbd = bgnbd.loc[:, ~bgnbd.columns.duplicated()] 

print("Files loaded!")
print(f"RFM shape   : {rfm.shape}")
print(f"BG/NBD shape: {bgnbd.shape}")

# ── 2. MERGE FEATURES 
df = rfm.merge(
    bgnbd[['CustomerID', 'predicted_purchases_90d', 'prob_alive']],
    on='CustomerID',
    how='inner'
)

print(f"\nMerged shape: {df.shape}")
print(df.head())

# ── 3. FEATURE ENGINEERING 
# Encode Segment and CustomerType
le_seg  = LabelEncoder()
le_type = LabelEncoder()

df['Segment_Enc']      = le_seg.fit_transform(df['Segment'])
df['CustomerType_Enc'] = le_type.fit_transform(df['CustomerType'])

# Revenue per transaction (proxy feature)
df['Revenue_Per_Transaction'] = df['Monetary'] / (df['Frequency'] + 1)

# Engagement score
df['Engagement_Score'] = df['F_Score'] * 0.4 + df['M_Score'] * 0.4 + df['R_Score'] * 0.2

print("\nFeatures engineered!")

# ── 4. DEFINE TARGET & FEATURES 
# Target: Monetary (total revenue per customer = CLV proxy)
# In a real project you'd use future revenue, but with 1 year
# of data we use total spend as the CLV label

feature_cols = [
    'Recency', 'Frequency', 'R_Score', 'F_Score', 'M_Score', 'RFM_Score',
    'predicted_purchases_90d', 'prob_alive',
    'Segment_Enc', 'CustomerType_Enc',
    'Revenue_Per_Transaction', 'Engagement_Score'
]

X = df[feature_cols]
y = df['Monetary']

print(f"\nFeatures : {len(feature_cols)}")
print(f"Samples  : {len(X)}")

# ── 5. TRAIN / TEST SPLIT 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTrain size: {len(X_train)}")
print(f"Test size : {len(X_test)}")

# ── 6. TRAIN XGBOOST 
print("\nTraining XGBoost...")

model = XGBRegressor(
    n_estimators    = 300,
    learning_rate   = 0.05,
    max_depth       = 5,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    random_state    = 42,
    verbosity       = 0
)

model.fit(
    X_train, y_train,
    eval_set        = [(X_test, y_test)],
    verbose         = False
)

print("XGBoost trained!")

# ── 7. EVALUATE 
y_pred = model.predict(X_test)
y_pred = np.clip(y_pred, 0, None)  # no negative CLV

mae  = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2   = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print(f"  MAE  (Mean Abs Error) : £{mae:,.2f}")
print(f"  RMSE (Root MSE)       : £{rmse:,.2f}")
print(f"  R²   (Explained Var)  : {r2:.4f}")
print("\n")

# ── 8. FEATURE IMPORTANCE 
importance_df = pd.DataFrame({
    'Feature'   : feature_cols,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(importance_df.to_string(index=False))

# ── 9. PREDICT CLV FOR ALL CUSTOMERS 
df['Predicted_CLV'] = np.clip(model.predict(X), 0, None)

# CLV Tier segmentation
df['CLV_Tier'] = pd.qcut(
    df['Predicted_CLV'],
    q     = 3,
    labels= ['Low', 'Medium', 'High']
)

print("\nCLV Tiers:")
print(df['CLV_Tier'].value_counts())

print("\nTop 10 Highest CLV Customers:")
top_clv = (
    df[['CustomerID', 'Predicted_CLV', 'Segment', 'CLV_Tier']]
    .sort_values('Predicted_CLV', ascending=False)
    .head(10)
    .round(2)
)
print(top_clv.to_string(index=False))

# ── 10. VISUALIZATIONS 
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('CLV Project — XGBoost Predictions', fontsize=16, fontweight='bold')

# Plot 1: Actual vs Predicted
axes[0, 0].scatter(y_test, y_pred, alpha=0.4, s=15, color='steelblue')
axes[0, 0].plot([y_test.min(), y_test.max()],
                [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 0].set_title(f'Actual vs Predicted CLV (R²={r2:.3f})')
axes[0, 0].set_xlabel('Actual CLV (£)')
axes[0, 0].set_ylabel('Predicted CLV (£)')

# Plot 2: Feature Importance
axes[0, 1].barh(
    importance_df['Feature'][::-1],
    importance_df['Importance'][::-1],
    color='coral'
)
axes[0, 1].set_title('Feature Importance')
axes[0, 1].set_xlabel('Importance Score')

# Plot 3: CLV Distribution
axes[1, 0].hist(df['Predicted_CLV'], bins=50, color='mediumseagreen', edgecolor='white')
axes[1, 0].set_title('Predicted CLV Distribution')
axes[1, 0].set_xlabel('Predicted CLV (£)')
axes[1, 0].set_ylabel('Number of Customers')

# Plot 4: Avg Predicted CLV by Segment
clv_by_seg = df.groupby('Segment')['Predicted_CLV'].mean().sort_values(ascending=False)
axes[1, 1].bar(clv_by_seg.index, clv_by_seg.values, color='mediumpurple')
axes[1, 1].set_title('Avg Predicted CLV by Segment')
axes[1, 1].set_xlabel('Segment')
axes[1, 1].set_ylabel('Avg Predicted CLV (£)')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('xgboost_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved xgboost_plots.png")

# ── 11. SAVE FINAL OUTPUT 
final_output = df[['CustomerID', 'Segment', 'Recency', 'Frequency',
                    'Monetary', 'RFM_Score', 'predicted_purchases_90d',
                    'prob_alive', 'Predicted_CLV', 'CLV_Tier']]
final_output.to_csv('clv_predictions.csv', index=False)
print("aved clv_predictions.csv")

