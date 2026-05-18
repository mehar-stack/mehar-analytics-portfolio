"""
Customer Segmentation — RFM Analysis + K-Means Clustering
Author: Mehar Kaleel | Business & Marketing Data Analyst
Dataset: 1,500 customers with purchase history across 5 Indian cities

Business Question:
  Which customer segments exist in our base, and what is the right
  marketing strategy for each to maximise retention and revenue?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

DATA_PATH   = '../data/customer_data.csv'
OUTPUT_PATH = '../output/'

plt.rcParams.update({
    'figure.facecolor':'white','axes.facecolor':'#FAFAFA',
    'axes.grid':True,'grid.alpha':0.3,
    'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
})

df = pd.read_csv(DATA_PATH)
print("=" * 60)
print("CUSTOMER SEGMENTATION — RFM + K-MEANS")
print("=" * 60)
print(f"Customers: {len(df):,}")

# ── RFM Scoring ───────────────────────────────────────────────────────────────
df['R'] = pd.qcut(df['last_purchase_days_ago'], 4, labels=[4,3,2,1]).astype(int)  # lower days = higher score
df['F'] = pd.qcut(df['total_orders'].rank(method='first'), 4, labels=[1,2,3,4]).astype(int)
df['M'] = pd.qcut(df['total_spend'].rank(method='first'), 4, labels=[1,2,3,4]).astype(int)
df['RFM_Score'] = df['R'] + df['F'] + df['M']

# ── K-Means Clustering ────────────────────────────────────────────────────────
features = ['last_purchase_days_ago','total_orders','total_spend']
X = df[features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal k
sil_scores = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil_scores[k] = silhouette_score(X_scaled, labels)

best_k = max(sil_scores, key=sil_scores.get)
print(f"\nOptimal clusters (silhouette): k = {best_k}")

km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df['cluster'] = km_final.fit_predict(X_scaled)

# ── Name segments by RFM characteristics ─────────────────────────────────────
cluster_profiles = (
    df.groupby('cluster')
      .agg(count=('customer_id','count'),
           avg_recency=('last_purchase_days_ago','mean'),
           avg_orders=('total_orders','mean'),
           avg_spend=('total_spend','mean'),
           avg_rfm=('RFM_Score','mean'))
      .round(1)
      .sort_values('avg_rfm', ascending=False)
)
cluster_profiles['rank'] = range(len(cluster_profiles))

# Segment name mapping
def name_segment(row):
    if row['avg_rfm'] >= 10:  return 'Champions'
    elif row['avg_rfm'] >= 8: return 'Loyal Customers'
    elif row['avg_rfm'] >= 6: return 'At-Risk'
    else:                     return 'Churned / Inactive'

cluster_profiles['segment_name'] = cluster_profiles.apply(name_segment, axis=1)
df = df.merge(cluster_profiles[['segment_name']], left_on='cluster', right_index=True)

print("\n── Cluster Profiles ──")
print(cluster_profiles.to_string())

# ── Marketing strategy per segment ───────────────────────────────────────────
strategies = {
    'Champions':        ('Reward & amplify', 'Loyalty program, referral incentives, early access to new products. They love the brand — make them ambassadors.'),
    'Loyal Customers':  ('Upsell & retain',  'Cross-sell premium tiers, birthday/anniversary offers. High LTV — protect at all costs.'),
    'At-Risk':          ('Win-back urgently', '"We miss you" email, limited-time discount, personalised recommendation. Act within 30 days.'),
    'Churned / Inactive':('Re-engage or let go','Aggressive re-engagement campaign with strong incentive. If no response in 60 days, suppress from active list.'),
}

print("\n── Marketing Strategies ──")
for seg, (action, detail) in strategies.items():
    count = len(df[df['segment_name']==seg])
    print(f"\n{seg} ({count:,} customers)")
    print(f"  Action : {action}")
    print(f"  Detail : {detail}")

# ── Visualisations ────────────────────────────────────────────────────────────
SEG_COLORS = {'Champions':'#185FA5','Loyal Customers':'#3B9AE1',
              'At-Risk':'#F5A623','Churned / Inactive':'#E84855'}

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Customer Segmentation — RFM + K-Means Analysis\nMehar Kaleel — Marketing Analytics Portfolio',
             fontsize=14, fontweight='bold')

# 1. Segment distribution
ax = axes[0, 0]
seg_counts = df['segment_name'].value_counts()
colors_pie  = [SEG_COLORS.get(s,'#888') for s in seg_counts.index]
ax.pie(seg_counts.values, labels=seg_counts.index, autopct='%1.1f%%',
       colors=colors_pie, startangle=90, wedgeprops={'edgecolor':'white','linewidth':1.5})
ax.set_title('Customer Segment Distribution', fontweight='bold')

# 2. Avg spend per segment
ax = axes[0, 1]
seg_spend = df.groupby('segment_name')['total_spend'].mean().sort_values()
bar_c = [SEG_COLORS.get(s,'#888') for s in seg_spend.index]
ax.barh(seg_spend.index, seg_spend.values/1e3, color=bar_c)
ax.set_xlabel('Avg Total Spend (₹K)')
ax.set_title('Avg Spend by Segment', fontweight='bold')

# 3. RFM scatter (Recency vs Spend, coloured by segment)
ax = axes[0, 2]
for seg, grp in df.groupby('segment_name'):
    ax.scatter(grp['last_purchase_days_ago'], grp['total_spend']/1e3,
               alpha=0.4, s=20, color=SEG_COLORS.get(seg,'#888'), label=seg)
ax.set_xlabel('Days Since Last Purchase (Recency)')
ax.set_ylabel('Total Spend (₹K)')
ax.set_title('Recency vs Spend by Segment', fontweight='bold')
ax.legend(fontsize=8, markerscale=2)

# 4. Orders distribution by segment
ax = axes[1, 0]
for seg, grp in df.groupby('segment_name'):
    ax.hist(grp['total_orders'], bins=15, alpha=0.6,
            color=SEG_COLORS.get(seg,'#888'), label=seg)
ax.set_xlabel('Total Orders')
ax.set_ylabel('Count')
ax.set_title('Order Frequency Distribution', fontweight='bold')
ax.legend(fontsize=8)

# 5. City-wise segment mix
ax = axes[1, 1]
city_seg = df.groupby(['city','segment_name']).size().unstack(fill_value=0)
city_seg_pct = city_seg.div(city_seg.sum(axis=1), axis=0) * 100
bottom = np.zeros(len(city_seg_pct))
for seg in city_seg_pct.columns:
    color = SEG_COLORS.get(seg,'#888')
    ax.barh(city_seg_pct.index, city_seg_pct[seg], left=bottom,
            color=color, label=seg)
    bottom += city_seg_pct[seg].values
ax.set_xlabel('% of customers')
ax.set_title('Segment Mix by City', fontweight='bold')
ax.legend(fontsize=8, bbox_to_anchor=(1,1))

# 6. Insight memo
ax = axes[1, 2]
ax.axis('off')
total = len(df)
champ_n    = len(df[df['segment_name']=='Champions'])
atrisk_n   = len(df[df['segment_name']=='At-Risk'])
champ_rev  = df[df['segment_name']=='Champions']['total_spend'].sum()
champ_pct  = champ_rev / df['total_spend'].sum() * 100

memo = f"""📋  INSIGHT MEMO

Segments identified: {best_k}
Total customers    : {total:,}

Champions ({champ_n:,} customers):
  → Drive {champ_pct:.0f}% of total revenue
  → Reward immediately

At-Risk ({atrisk_n:,} customers):
  → ₹{df[df['segment_name']=='At-Risk']['total_spend'].sum()/1e6:.1f}M at risk of churning
  → Launch win-back NOW

Top city: {df.groupby('city')['total_spend'].sum().idxmax()}
  (highest revenue concentration)

RECOMMENDATION:
Personalise by segment — one
message does NOT fit all.
RFM-based targeting typically
lifts campaign conversion 2–4x
vs broadcast marketing.
"""
ax.text(0.05, 0.95, memo, transform=ax.transAxes, va='top',
        fontsize=10, family='monospace',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#EEEDFE', edgecolor='#3C3489', alpha=0.9))

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}customer_segmentation_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Dashboard saved → {OUTPUT_PATH}customer_segmentation_dashboard.png")
df[['customer_id','segment_name','R','F','M','RFM_Score','total_spend','total_orders']].to_csv(
    f'{OUTPUT_PATH}rfm_segments.csv', index=False)
print("✓ RFM segment file exported")
print("Analysis complete ✓")
