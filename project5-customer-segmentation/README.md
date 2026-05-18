# Project 5 — Customer Segmentation: RFM + K-Means Clustering

## Business Question
Which customer segments exist in our base, and what is the right marketing strategy for each?

## Dataset
1,500 customers · purchase history · 5 Indian cities · 5 product categories

## Methodology
1. Built **RFM scores** (Recency, Frequency, Monetary) for each customer
2. Applied **K-Means clustering** (k=6 determined by silhouette score)
3. Named segments meaningfully and mapped marketing strategies

## Segments Identified
| Segment | Count | Avg Spend | Strategy |
|---------|-------|-----------|----------|
| Champions | 251 | ₹37,884 | Loyalty program, referral incentives |
| Loyal Customers | 499 | ₹24,022 | Upsell, cross-sell, protect LTV |
| At-Risk | 481 | ₹15,960 | Win-back campaign within 30 days |
| Churned / Inactive | 269 | ₹9,888 | Strong re-engagement or suppress |

## Key Insight
Champions (17% of base) drive disproportionate revenue. At-Risk segment (32%) represents significant churn risk — prioritise immediately.

## Tools
`Python` · `scikit-learn` · `pandas` · `matplotlib`
