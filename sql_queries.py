import pandas as pd
import warnings
warnings.filterwarnings('ignore')


rfm = pd.read_csv('rfm_features.csv', dtype={'CustomerID': str})
df  = pd.read_csv('Online Retail.csv', dtype={'CustomerID': str}, encoding='utf-8-sig')

df = df.dropna(subset=['CustomerID'])
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
df['TotalPrice']  = df['Quantity'] * df['UnitPrice']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], dayfirst=True)

print("=" * 55)
print("     SQL-STYLE BUSINESS QUERIES — CLV PROJECT")
print("=" * 55)


# Q1: Overall Business Summary
# SELECT COUNT(DISTINCT CustomerID), COUNT(DISTINCT InvoiceNo),
#        SUM(TotalPrice), AVG(order_total) FROM orders

print("\nQ1: Overall Business Summary")
print("-" * 40)
order_totals = df.groupby('InvoiceNo')['TotalPrice'].sum()
print(f"  Total Revenue    : £{df['TotalPrice'].sum():,.2f}")
print(f"  Unique Customers : {df['CustomerID'].nunique():,}")
print(f"  Unique Orders    : {df['InvoiceNo'].nunique():,}")
print(f"  Avg Order Value  : £{order_totals.mean():,.2f}")


# Q2: Top 10 Customers by Revenue
# SELECT CustomerID, SUM(TotalPrice) AS Revenue
# FROM orders GROUP BY CustomerID
# ORDER BY Revenue DESC LIMIT 10

print("\nQ2: Top 10 Customers by Revenue")
print("-" * 40)
top_customers = (
    df.groupby('CustomerID')['TotalPrice']
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
    .rename(columns={'TotalPrice': 'Revenue (£)'})
    .round(2)
)
print(top_customers.to_string(index=False))


# Q3: Monthly Revenue Trend
# SELECT DATE_TRUNC('month', InvoiceDate) AS Month,
#        SUM(TotalPrice) AS Revenue
# FROM orders GROUP BY Month ORDER BY Month

print("\nQ3: Monthly Revenue Trend")
print("-" * 40)
df['Month'] = df['InvoiceDate'].dt.to_period('M')
monthly = (
    df.groupby('Month')['TotalPrice']
    .sum()
    .reset_index()
    .rename(columns={'TotalPrice': 'Revenue (£)'})
)
monthly['Revenue (£)'] = monthly['Revenue (£)'].round(2)
print(monthly.to_string(index=False))


# Q4: Top 10 Countries by Revenue
# SELECT Country, SUM(TotalPrice) AS Revenue
# FROM orders GROUP BY Country
# ORDER BY Revenue DESC LIMIT 10

print("\nQ4: Top 10 Countries by Revenue")
print("-" * 40)
country_rev = (
    df.groupby('Country')['TotalPrice']
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
    .rename(columns={'TotalPrice': 'Revenue (£)'})
    .round(2)
)
print(country_rev.to_string(index=False))


# Q5: Segment-wise Summary
# SELECT Segment, COUNT(*) AS Customers,
#        AVG(Monetary), AVG(Frequency), AVG(Recency)
# FROM rfm GROUP BY Segment ORDER BY AVG(Monetary) DESC

print("\nQ5: Customer Segment Summary")
print("-" * 40)
seg_summary = (
    rfm.groupby('Segment')
    .agg(
        Customers     = ('CustomerID', 'count'),
        Avg_Revenue   = ('Monetary',   'mean'),
        Avg_Frequency = ('Frequency',  'mean'),
        Avg_Recency   = ('Recency',    'mean')
    )
    .round(2)
    .sort_values('Avg_Revenue', ascending=False)
    .reset_index()
)
print(seg_summary.to_string(index=False))


# Q6: Revenue Concentration — killer interview talking point
# SELECT Segment, SUM(Monetary)/total*100 AS Revenue_Pct
# FROM rfm GROUP BY Segment ORDER BY Revenue_Pct DESC

print("\nQ6: Revenue Concentration by Segment")
print("-" * 40)
total_rev = rfm['Monetary'].sum()
seg_rev_pct = (
    rfm.groupby('Segment')['Monetary']
    .sum()
    .reset_index()
    .assign(Revenue_Pct=lambda x: (x['Monetary'] / total_rev * 100).round(2))
    .sort_values('Revenue_Pct', ascending=False)
    .drop(columns='Monetary')
)
print(seg_rev_pct.to_string(index=False))


# Q7: Repeat vs One-Time Customers
# SELECT CASE WHEN Frequency > 1 THEN 'Repeat'
#        ELSE 'One-Time' END AS Type, COUNT(*), AVG(Monetary)
# FROM rfm GROUP BY Type

print("\nQ7: Repeat vs One-Time Customers")
print("-" * 40)
rfm['CustomerType'] = rfm['Frequency'].apply(
    lambda x: 'Repeat Customer' if x > 1 else 'One-Time Customer'
)
repeat_summary = (
    rfm.groupby('CustomerType')
    .agg(Count=('CustomerID','count'), Avg_Revenue=('Monetary','mean'))
    .round(2)
    .reset_index()
)
print(repeat_summary.to_string(index=False))


# Q8: Best Performing Month
# SELECT Month, MAX(Revenue) FROM monthly_revenue

print("\nQ8: Best Performing Month")
print("-" * 40)
monthly_raw = df.groupby('Month')['TotalPrice'].sum()
best_month  = monthly_raw.idxmax()
best_rev    = monthly_raw.max()
print(f"  Best Month : {best_month}")
print(f"  Revenue    : £{best_rev:,.2f}")

print("\n")
print("All queries done.")
