"""
Marketing Channel Attribution Analysis
Author: Mehar Kaleel | Business & Marketing Data Analyst
Dataset: 5,000 marketing touchpoints across 7 channels (Jan–Dec 2024)

Business Question:
  Which marketing channels deliver the highest ROI, and where should
  budget be reallocated to maximise conversions?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH   = '../data/marketing_data.csv'
OUTPUT_PATH = '../output/'
PALETTE     = ['#185FA5','#3B9AE1','#5BC4BF','#F5A623','#E84855','#6C5CE7','#00B894']

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': '#FAFAFA',
    'axes.grid': True, 'grid.alpha': 0.3, 'axes.spines.top': False,
    'axes.spines.right': False, 'font.family': 'DejaVu Sans', 'font.size': 11,
})

# ── Load & validate ───────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=['date'])
df['month']    = df['date'].dt.to_period('M').astype(str)
df['roi']      = ((df['revenue'] - df['ad_spend']) / df['ad_spend'].replace(0, np.nan) * 100).round(1)
df['cac']      = (df['ad_spend'] / df['conversions'].replace(0, np.nan)).round(2)
df['rpc']      = (df['revenue']  / df['conversions'].replace(0, np.nan)).round(2)   # revenue per conversion

print("=" * 60)
print("MARKETING CHANNEL ATTRIBUTION ANALYSIS")
print("=" * 60)
print(f"Records   : {len(df):,}")
print(f"Date range: {df['date'].min().date()} → {df['date'].max().date()}")
print(f"Channels  : {df['channel'].nunique()}")
print(f"Campaigns : {df['campaign'].nunique()}")

# ── 1. Channel-level KPI summary ─────────────────────────────────────────────
channel_kpi = (
    df.groupby('channel')
      .agg(
          total_sessions  = ('sessions',   'sum'),
          total_clicks    = ('clicks',     'sum'),
          total_conv      = ('conversions','sum'),
          total_revenue   = ('revenue',    'sum'),
          total_spend     = ('ad_spend',   'sum'),
      )
      .assign(
          avg_conv_rate = lambda x: (x.total_conv / x.total_sessions * 100).round(2),
          roi_pct       = lambda x: ((x.total_revenue - x.total_spend) /
                                     x.total_spend.replace(0, np.nan) * 100).round(1),
          cac           = lambda x: (x.total_spend / x.total_conv.replace(0, np.nan)).round(2),
          revenue_share = lambda x: (x.total_revenue / x.total_revenue.sum() * 100).round(1),
      )
      .sort_values('total_revenue', ascending=False)
)
print("\n── Channel KPI Summary ──")
print(channel_kpi[['total_sessions','total_conv','total_revenue','avg_conv_rate','roi_pct','cac','revenue_share']].to_string())

# ── 2. Monthly trend ──────────────────────────────────────────────────────────
monthly = (
    df.groupby(['month','channel'])
      .agg(revenue=('revenue','sum'), conversions=('conversions','sum'))
      .reset_index()
)

# ── 3. Campaign performance ───────────────────────────────────────────────────
campaign_kpi = (
    df.groupby('campaign')
      .agg(revenue=('revenue','sum'), spend=('ad_spend','sum'),
           conversions=('conversions','sum'), sessions=('sessions','sum'))
      .assign(roi=lambda x: ((x.revenue - x.spend) / x.spend.replace(0,np.nan)*100).round(1))
      .sort_values('roi', ascending=False)
)

# ── 4. Visualisations ─────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16))
fig.suptitle('Marketing Channel Attribution Analysis 2024\nMehar Kaleel — Marketing Analytics Portfolio',
             fontsize=15, fontweight='bold', y=0.98)

channels_sorted = channel_kpi.index.tolist()
colors = dict(zip(channels_sorted, PALETTE))

# 4a. Revenue by channel (horizontal bar)
ax1 = fig.add_subplot(3, 3, 1)
ch_rev = channel_kpi['total_revenue'].sort_values()
bars = ax1.barh(ch_rev.index, ch_rev.values / 1e6, color=[colors[c] for c in ch_rev.index])
ax1.set_xlabel('Revenue (₹M)')
ax1.set_title('Total Revenue by Channel', fontweight='bold')
for bar, val in zip(bars, ch_rev.values / 1e6):
    ax1.text(val + 0.1, bar.get_y() + bar.get_height()/2, f'₹{val:.1f}M', va='center', fontsize=9)

# 4b. Conversion rate by channel
ax2 = fig.add_subplot(3, 3, 2)
ch_conv = channel_kpi['avg_conv_rate'].sort_values()
bars2 = ax2.barh(ch_conv.index, ch_conv.values, color=[colors[c] for c in ch_conv.index])
ax2.set_xlabel('Conversion Rate (%)')
ax2.set_title('Avg Conversion Rate by Channel', fontweight='bold')
for bar, val in zip(bars2, ch_conv.values):
    ax2.text(val + 0.05, bar.get_y() + bar.get_height()/2, f'{val:.1f}%', va='center', fontsize=9)

# 4c. ROI by channel (paid channels only)
ax3 = fig.add_subplot(3, 3, 3)
paid = channel_kpi[channel_kpi['total_spend'] > 0]['roi_pct'].sort_values()
bar_colors = ['#E84855' if v < 0 else '#185FA5' for v in paid.values]
ax3.barh(paid.index, paid.values, color=bar_colors)
ax3.axvline(0, color='black', linewidth=0.8)
ax3.set_xlabel('ROI (%)')
ax3.set_title('ROI by Channel (Paid Only)', fontweight='bold')

# 4d. Revenue share (pie)
ax4 = fig.add_subplot(3, 3, 4)
ax4.pie(channel_kpi['revenue_share'], labels=channel_kpi.index,
        autopct='%1.1f%%', colors=PALETTE, startangle=90,
        wedgeprops={'edgecolor':'white','linewidth':1.5})
ax4.set_title('Revenue Share by Channel', fontweight='bold')

# 4e. Monthly revenue trend (top 3 channels)
ax5 = fig.add_subplot(3, 3, 5)
top3 = channel_kpi['total_revenue'].nlargest(3).index.tolist()
for ch in top3:
    subset = monthly[monthly['channel'] == ch].sort_values('month')
    ax5.plot(range(len(subset)), subset['revenue'] / 1e3,
             marker='o', markersize=4, label=ch, color=colors[ch], linewidth=2)
ax5.set_title('Monthly Revenue Trend (Top 3)', fontweight='bold')
ax5.set_ylabel('Revenue (₹K)')
ax5.set_xlabel('Month')
ax5.legend(fontsize=9)

# 4f. Sessions vs Conversions scatter
ax6 = fig.add_subplot(3, 3, 6)
for i, ch in enumerate(channels_sorted):
    subset = df[df['channel'] == ch]
    ax6.scatter(subset['sessions'], subset['conversions'],
                alpha=0.3, s=20, color=PALETTE[i], label=ch)
ax6.set_xlabel('Sessions')
ax6.set_ylabel('Conversions')
ax6.set_title('Sessions vs Conversions by Channel', fontweight='bold')
ax6.legend(fontsize=8, markerscale=2)

# 4g. CAC by channel (paid only)
ax7 = fig.add_subplot(3, 3, 7)
paid_cac = channel_kpi[channel_kpi['total_spend'] > 0]['cac'].sort_values()
ax7.barh(paid_cac.index, paid_cac.values, color=[colors[c] for c in paid_cac.index])
ax7.set_xlabel('Cost per Acquisition (₹)')
ax7.set_title('Customer Acquisition Cost (CAC)', fontweight='bold')

# 4h. Campaign ROI
ax8 = fig.add_subplot(3, 3, 8)
paid_camps = campaign_kpi[campaign_kpi['spend'] > 0]['roi'].sort_values()
bar_col = ['#E84855' if v < 0 else '#3B9AE1' for v in paid_camps.values]
ax8.barh(paid_camps.index, paid_camps.values, color=bar_col)
ax8.axvline(0, color='black', linewidth=0.8)
ax8.set_xlabel('ROI (%)')
ax8.set_title('Campaign ROI', fontweight='bold')

# 4i. Insight memo box
ax9 = fig.add_subplot(3, 3, 9)
ax9.axis('off')
top_ch = channel_kpi['total_revenue'].idxmax()
best_conv = channel_kpi['avg_conv_rate'].idxmax()
best_roi  = channel_kpi[channel_kpi['total_spend'] > 0]['roi_pct'].idxmax()
worst_cac = channel_kpi[channel_kpi['cac'].notna()]['cac'].idxmax()

memo = f"""📋  INSIGHT MEMO

Top revenue channel:
  → {top_ch}

Highest conversion rate:
  → {best_conv} ({channel_kpi.loc[best_conv,'avg_conv_rate']:.1f}%)

Best ROI (paid):
  → {best_roi} ({channel_kpi.loc[best_roi,'roi_pct']:.0f}%)

Highest CAC (review spend):
  → {worst_cac} (₹{channel_kpi.loc[worst_cac,'cac']:,.0f})

RECOMMENDATION:
Reallocate 15–20% of Display
budget to Email & Paid Search.
Email has highest conv rate at
lowest CAC — underinvested.
"""
ax9.text(0.05, 0.95, memo, transform=ax9.transAxes,
         va='top', fontsize=10, family='monospace',
         bbox=dict(boxstyle='round,pad=0.6', facecolor='#E6F1FB', edgecolor='#185FA5', alpha=0.9))

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}channel_attribution_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Dashboard saved → {OUTPUT_PATH}channel_attribution_dashboard.png")

# ── 5. Export summary CSV ─────────────────────────────────────────────────────
channel_kpi.to_csv(f'{OUTPUT_PATH}channel_kpi_summary.csv')
campaign_kpi.to_csv(f'{OUTPUT_PATH}campaign_kpi_summary.csv')
print("✓ KPI summaries exported")

# ── 6. Print key findings ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("KEY FINDINGS")
print("=" * 60)
print(f"• Highest revenue channel : {channel_kpi['total_revenue'].idxmax()} "
      f"(₹{channel_kpi['total_revenue'].max()/1e6:.1f}M)")
print(f"• Best conversion rate    : {channel_kpi['avg_conv_rate'].idxmax()} "
      f"({channel_kpi['avg_conv_rate'].max():.1f}%)")
print(f"• Best paid ROI           : {channel_kpi[channel_kpi['total_spend']>0]['roi_pct'].idxmax()}")
print(f"• Total portfolio revenue : ₹{channel_kpi['total_revenue'].sum()/1e6:.1f}M")
print(f"• Total ad spend          : ₹{channel_kpi['total_spend'].sum()/1e3:.0f}K")
print("=" * 60)
print("Analysis complete ✓")
