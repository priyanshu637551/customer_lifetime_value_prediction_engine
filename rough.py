import pandas as pd
df = pd.read_csv('Online Retail.csv', dtype={'CustomerID': str}, encoding='latin-1')
print(df.columns.tolist())
print(df.head(2))