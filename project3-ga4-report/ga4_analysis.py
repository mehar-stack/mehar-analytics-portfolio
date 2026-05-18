"""
Web & Campaign Performance Report (GA4-style)
Author: Mehar Kaleel | Business & Marketing Data Analyst
Dataset: 4,000 sessions across pages, devices, and traffic sources (Jan–Dec 2024)

Business Question:
  Which traffic sources and landing pages drive the most engaged,
  conversion-ready visitors — and where is budget being wasted?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

DATA_PATH   = 'data/ga4_data.csv'
OUTPUT_PATH = 'output/'

plt.rcParams.update({
    'figure.facecolor':'white','axes.facecolor':'#FAFAFA',
    'axes.grid':True,'grid.alpha':0.3,
    'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
})

df = pd.read_csv(DATA_PATH, parse_dates=['date'])
df['month'] = df['date'].dt.to_period('M').astype(str)
df['source'] = df['source_medium'].str.split('/').str[0]
df['medium'] = df['source_medium'].str.split('/').str[1]
df['bounce_rate'] = df['bounced'] / df['sessions']

print("=" * 60)
print("WEB & CAMPAIGN PERFORMANCE REPORT (GA4)")
print("=" * 60)
print(f"Sessions: {df['sessions'].sum():,}  |  Pageviews: {df['pageviews'].sum():,}")
print(f"Overall goal conversion rate: {df['goal_completion'].sum()/df['sessions'].sum()*100:.2f}%")
print(f"Avg session duration: {df['avg_session_duration'].mean():.0f}s")

# ── Source/medium KPIs ────────────────────────────────────────────────────────
src_kpi = (
    df.groupby('source_medium')
      .agg(sessions=('sessions','sum'), pageviews=('pageviews','sum'),
           goals=('goal_completion','sum'), bounced=('bounced','sum'),
           avg_duration=('avg_session_duration','mean'))
      .assign(conv_rate=lambda x: (x.goals/x.sessions*100).round(2),
              bounce_rate=lambda x: (x.bounced/x.sessions*100).round(1),
              pages_per_session=lambda x: (x.pageviews/x.sessions).round(1))
      .sort_values('sessions', ascending=False)
      .head(8)
)
print("\n── Top Sources by Sessions ──")
print(src_kpi[['sessions','goals','conv_rate','bounce_rate','avg_duration']].to_string())

# ── Landing page performance ──────────────────────────────────────────────────
page_kpi = (
    df.groupby('landing_page')
      .agg(sessions=('sessions','sum'), goals=('goal_completion','sum'),
           bounced=('bounced','sum'), avg_dur=('avg_session_duration','mean'))
      .assign(conv_rate=lambda x: (x.goals/x.sessions*100).round(2),
              bounce_rate=lambda x: (x.bounced/x.sessions*100).round(1))
      .sort_values('conv_rate', ascending=False)
)
print("\n── Landing Page Conversion Rates ──")
print(page_kpi.to_string())

# ── Device breakdown ─────────────────────────────────────────────────────────
device_kpi = (
    df.groupby('device')
      .agg(sessions=('sessions','sum'), goals=('goal_completion','sum'),
           avg_dur=('avg_session_duration','mean'), bounced=('bounced','sum'))
      .assign(conv_rate=lambda x: (x.goals/x.sessions*100).round(2),
              bounce_rate=lambda x: (x.bounced/x.sessions*100).round(1))
)

# ── Visualisations ────────────────────────────────────────────────────────────
PALETTE = ['#185FA5','#3B9AE1','#5BC4BF','#F5A623','#E84855','#6C5CE7','#00B894','#FDCB6E']
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Web & Campaign Performance Report 2024\nMehar Kaleel — Marketing Analytics Portfolio',
             fontsize=14, fontweight='bold')

# 1. Sessions by source
ax = axes[0, 0]
sess = src_kpi['sessions'].sort_values()
ax.barh(sess.index, sess.values, color=PALETTE[:len(sess)])
ax.set_xlabel('Sessions')
ax.set_title('Sessions by Source/Medium', fontweight='bold')

# 2. Conversion rate by source
ax = axes[0, 1]
cvr = src_kpi['conv_rate'].sort_values()
bar_c = ['#E84855' if v < 3 else '#185FA5' for v in cvr.values]
ax.barh(cvr.index, cvr.values, color=bar_c)
ax.set_xlabel('Conversion Rate (%)')
ax.set_title('Conversion Rate by Source', fontweight='bold')
ax.axvline(cvr.mean(), color='orange', linestyle='--', linewidth=1.5, label=f'Avg: {cvr.mean():.1f}%')
ax.legend(fontsize=9)

# 3. Bounce rate vs conversion (scatter)
ax = axes[0, 2]
ax.scatter(src_kpi['bounce_rate'], src_kpi['conv_rate'],
           s=src_kpi['sessions']/5, alpha=0.7, color='#185FA5')
for idx, row in src_kpi.iterrows():
    ax.annotate(idx.split('/')[0], (row['bounce_rate'], row['conv_rate']),
                fontsize=8, alpha=0.8)
ax.set_xlabel('Bounce Rate (%)')
ax.set_ylabel('Conversion Rate (%)')
ax.set_title('Bounce Rate vs Conversion\n(bubble = session volume)', fontweight='bold')

# 4. Landing page conversion
ax = axes[1, 0]
pg = page_kpi['conv_rate'].sort_values()
ax.barh(pg.index, pg.values, color='#6C5CE7')
ax.set_xlabel('Conversion Rate (%)')
ax.set_title('Landing Page Conversion Rates', fontweight='bold')

# 5. Device split pie
ax = axes[1, 1]
ax.pie(device_kpi['sessions'], labels=device_kpi.index,
       autopct='%1.1f%%', colors=['#3B9AE1','#185FA5','#5BC4BF'],
       startangle=90, wedgeprops={'edgecolor':'white','linewidth':1.5})
ax.set_title('Session Share by Device', fontweight='bold')

# 6. Insight memo
ax = axes[1, 2]
ax.axis('off')
best_src = src_kpi['conv_rate'].idxmax()
worst_bounce = src_kpi['bounce_rate'].idxmax()
best_page = page_kpi['conv_rate'].idxmax()
memo = f"""📋  INSIGHT MEMO

Best converting source:
  → {best_src.split('/')[0]}
  ({src_kpi.loc[best_src,'conv_rate']:.1f}% conv rate)

Highest bounce source:
  → {worst_bounce.split('/')[0]}
  ({src_kpi.loc[worst_bounce,'bounce_rate']:.0f}% bounce — review landing)

Best landing page:
  → {best_page}
  ({page_kpi.loc[best_page,'conv_rate']:.1f}% conv rate)

Device insight:
  Mobile is largest share —
  ensure mobile UX is optimised,
  especially on top landing pages.

RECOMMENDATION:
Increase budget to top-converting
sources. A/B test landing page
copy for high-bounce sources.
"""
ax.text(0.05, 0.95, memo, transform=ax.transAxes, va='top',
        fontsize=10, family='monospace',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#FAEEDA', edgecolor='#854F0B', alpha=0.9))

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}ga4_performance_report.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Report saved → {OUTPUT_PATH}ga4_performance_report.png")
print("Analysis complete ✓")
