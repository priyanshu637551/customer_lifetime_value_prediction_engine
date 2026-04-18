# 🏆 Customer Lifetime Value (CLV) Prediction Engine

> Predicting future customer revenue using RFM analysis, BG/NBD probabilistic modeling, XGBoost, and K-Means segmentation — built on real e-commerce transaction data.

---

## 📊 Business Problem

Not all customers are equal. A small subset of customers drives the majority of revenue — yet most businesses treat all customers the same.

This project answers three critical business questions:
- **Who are my most valuable customers?**
- **How much revenue will each customer generate in the next 90 days?**
- **Which customers am I at risk of losing?**

**Key Finding:** The top 15% of customers drive ~78% of total revenue — making CLV prediction a high-ROI business problem.

---

## 🏗️ Project Architecture

```
Raw Transactions
      │
      ▼
┌─────────────┐     ┌─────────────┐     ┌──────────────┐
│   eda.py    │────▶│   rfm.py    │────▶│ sql_queries  │
│ Exploration │     │  Features   │     │  .py         │
└─────────────┘     └─────────────┘     └──────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  bgnbd.py   │
                    │ Purchase    │
                    │ Prediction  │
                    └─────────────┘
                           │
                           ▼
                    ┌──────────────┐
                    │xgboost_clv   │
                    │    .py       │
                    │ CLV Modeling │
                    └──────────────┘
                           │
                    ┌──────┴───────┐
                    ▼              ▼
             ┌───────────┐  ┌───────────┐
             │segmentation│  │dashboard  │
             │   .py      │  │   .py     │
             │ Clustering │  │ Plotly UI │
             └───────────┘  └───────────┘
```

---

## 📁 File Structure

```
CLV_Project/
│
├── Online Retail.csv            ← Raw dataset (UCI Online Retail)
│
├── eda.py                       ← Exploratory Data Analysis
├── rfm.py                       ← RFM Feature Engineering
├── sql_queries.py               ← SQL-style Business Queries
├── bgnbd.py                     ← BG/NBD Probabilistic Model
├── xgboost_clv.py               ← XGBoost CLV Prediction
├── segmentation.py              ← K-Means Customer Clustering
├── dashboard.py                 ← Interactive Plotly Dashboard
│
├── rfm_features.csv             ← Generated: RFM scores per customer
├── bgnbd_features.csv           ← Generated: Purchase predictions
├── clv_predictions.csv          ← Generated: CLV scores per customer
├── clv_segmented.csv            ← Generated: Final output with clusters
│
├── eda_plots.png                ← EDA visualizations
├── rfm_plots.png                ← RFM analysis plots
├── bgnbd_plots.png              ← BG/NBD model plots
├── xgboost_plots.png            ← Model performance plots
├── segmentation_plots.png       ← Clustering visualizations
└── clv_dashboard.html           ← Interactive dashboard (open in browser)
```

---

## 🔬 Methodology

### 1. Exploratory Data Analysis (`eda.py`)
- Loaded and cleaned 541,909 transactions
- Removed cancellations, nulls, and invalid records
- Analyzed monthly revenue trends, top countries, and order distributions

### 2. RFM Feature Engineering (`rfm.py`)
- Computed **Recency**, **Frequency**, and **Monetary** value per customer
- Scored each metric on a 1–5 scale using quantile binning
- Segmented 4,338 customers into 7 behavioural groups:
  - Champions, Loyal Customers, Potential Loyalists, Recent Customers, At Risk, Hibernating, Lost

### 3. SQL-Style Business Queries (`sql_queries.py`)
- 8 business queries covering revenue concentration, segment performance, monthly trends, and customer behaviour
- Each query includes the equivalent SQL comment for interview readiness

### 4. BG/NBD Model (`bgnbd.py`)
- Fitted a **Beta-Geometric/Negative Binomial Distribution** model using the `lifetimes` library
- Predicted number of purchases per customer in the next 90 days
- Computed probability each customer is still active

### 5. XGBoost CLV Model (`xgboost_clv.py`)
- Combined RFM scores + BG/NBD predictions into a unified feature set (12 features)
- Trained XGBoost regressor to predict total customer revenue
- Evaluated on held-out test set with MAE, RMSE, and R²

### 6. K-Means Segmentation (`segmentation.py`)
- Used elbow method + silhouette scoring to find optimal K
- Clustered customers on CLV-relevant features
- Labelled clusters as VIP, Loyal Mid-Tier, and Occasional Buyers

### 7. Interactive Dashboard (`dashboard.py`)
- Built a 6-panel Plotly dashboard covering:
  - Revenue by segment, CLV distribution, top customers, cluster analysis
- Saved as a single shareable `clv_dashboard.html` file

---

## 📈 Results

| Metric | Value |
|---|---|
| Total Customers Analysed | 4,338 |
| Total Historical Revenue | £8,911,407 |
| Total Predicted CLV (90d) | £9,070,083 |
| Avg Predicted CLV per Customer | £2,090 |
| High CLV Customers Identified | 1,446 |
| Top 15% Customers → Revenue Share | ~78% |

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lifetimes plotly
```

### 2. Add Dataset
Download the [UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail) and save as `Online Retail.csv` in the project folder.

### 3. Run Pipeline in Order
```bash
python eda.py
python rfm.py
python sql_queries.py
python bgnbd.py
python xgboost_clv.py
python segmentation.py
python dashboard.py
```

### 4. View Dashboard
Open `clv_dashboard.html` in any browser.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas | Data manipulation |
| Scikit-learn | K-Means clustering, preprocessing |
| XGBoost | CLV regression model |
| Lifetimes | BG/NBD probabilistic modeling |
| Plotly | Interactive dashboard |
| Matplotlib / Seaborn | Static visualizations |

---

## 💬 Interview Talking Points

**1. Business Impact**
> "The top 15% of customers drive ~78% of revenue. By predicting which customers fall into this group before they churn, the business can allocate retention budgets 5x more efficiently."

**2. Modeling Approach**
> "I combined a probabilistic BG/NBD model for purchase frequency with XGBoost for revenue prediction — this two-stage approach mirrors how industry CLV models work at companies like Shopify and Amazon."

**3. Segmentation Value**
> "K-Means clustering on top of CLV predictions identified VIP customers with avg predicted CLV of £X — these are the customers a CRM team should prioritize for personalized outreach."

---

## 📚 Dataset

**UCI Online Retail Dataset**
- Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail)
- Records: 541,909 transactions
- Period: December 2010 – December 2011
- Region: UK-based online retailer

---

## 👤 Author

Built as a portfolio project demonstrating end-to-end data science skills across business analytics, probabilistic modeling, machine learning, and data visualization.
