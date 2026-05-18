"""
Lead Qualification Funnel Analysis
Author: Mehar Kaleel | Business & Marketing Data Analyst
Dataset: 3,000 B2B leads across 5 sources and 5 industries (Jan–Dec 2024)

Business Question:
  Where in the sales funnel are we losing the most leads, and which
  source / industry produces the highest quality pipeline?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

DATA_PATH   = '../data/leads_data.csv'
OUTPUT_PATH = '../output/'
PALETTE     = ['#185FA5','#3B9AE1','#5BC4BF','#F5A623','#E84855']

plt.rcParams.update({
    'figure.facecolor':'white','axes.facecolor':'#FAFAFA',
    'axes.grid':True,'grid.alpha':0.3,
    'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
})

df = pd.read_csv(DATA_PATH, parse_dates=['lead_date'])

# ── Funnel conversion rates ───────────────────────────────────────────────────
stages = ['visitor','mql','sql','opportunity','closed_won']
stage_labels = ['Visitor','MQL','SQL','Opportunity','Closed Won']
totals = {s: df[s].sum() for s in stages}

print("=" * 60)
print("LEAD QUALIFICATION FUNNEL ANALYSIS")
print("=" * 60)
print(f"Total leads in dataset: {len(df):,}")
print("\n── Funnel Stage Volumes ──")
for s, l in zip(stages, stage_labels):
    rate = totals[s]/totals['visitor']*100
    print(f"  {l:<15}: {totals[s]:>5,}  ({rate:.1f}% of visitors)")

# ── Stage-to-stage drop-off ───────────────────────────────────────────────────
dropoffs = []
for i in range(1, len(stages)):
    prev, curr = stages[i-1], stages[i]
    rate = totals[curr]/totals[prev]*100
    dropoffs.append({'from':stage_labels[i-1],'to':stage_labels[i],'rate':rate,'lost':totals[prev]-totals[curr]})
dropoff_df = pd.DataFrame(dropoffs)
print("\n── Stage-to-Stage Conversion Rates ──")
print(dropoff_df.to_string(index=False))

# ── By source ────────────────────────────────────────────────────────────────
source_kpi = (
    df.groupby('source')
      .agg(leads=('visitor','sum'), mqls=('mql','sum'),
           sqls=('sql','sum'), opps=('opportunity','sum'),
           won=('closed_won','sum'), revenue=('deal_value','sum'))
      .assign(lead_to_won=lambda x: (x.won/x.leads*100).round(1),
              avg_deal=lambda x: (x.revenue/x.won.replace(0,np.nan)).round(0))
      .sort_values('revenue', ascending=False)
)
print("\n── Performance by Lead Source ──")
print(source_kpi.to_string())

# ── By industry ──────────────────────────────────────────────────────────────
industry_kpi = (
    df.groupby('industry')
      .agg(leads=('visitor','sum'), won=('closed_won','sum'), revenue=('deal_value','sum'))
      .assign(win_rate=lambda x: (x.won/x.leads*100).round(1),
              avg_deal=lambda x: (x.revenue/x.won.replace(0,np.nan)).round(0))
      .sort_values('revenue', ascending=False)
)

# ── Visualisations ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Lead Qualification Funnel Analysis 2024\nMehar Kaleel — Marketing Analytics Portfolio',
             fontsize=14, fontweight='bold')

# 1. Funnel chart
ax = axes[0, 0]
vals = [totals[s] for s in stages]
max_w = max(vals)
colors_funnel = ['#185FA5','#3B9AE1','#5BC4BF','#F5A623','#00B894']
bar_height = 0.6
for i, (v, l, c) in enumerate(zip(vals, stage_labels, colors_funnel)):
    width = v / max_w
    ax.barh(i, width, height=bar_height, color=c, alpha=0.85)
    ax.text(width + 0.01, i, f'{l}: {v:,}', va='center', fontsize=10)
ax.set_xlim(0, 1.35)
ax.set_yticks([])
ax.set_xlabel('Relative Volume')
ax.set_title('Sales Funnel Overview', fontweight='bold')

# 2. Stage-to-stage conversion
ax = axes[0, 1]
bar_c = ['#E84855' if r < 40 else '#185FA5' for r in dropoff_df['rate']]
bars = ax.bar(dropoff_df.apply(lambda r: f"{r['from']}→{r['to']}", axis=1),
              dropoff_df['rate'], color=bar_c)
ax.set_ylabel('Conversion Rate (%)')
ax.set_title('Stage-to-Stage Conversion', fontweight='bold')
ax.tick_params(axis='x', rotation=20)
for bar, val in zip(bars, dropoff_df['rate']):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f'{val:.1f}%', ha='center', fontsize=9)

# 3. Revenue by source
ax = axes[0, 2]
rev = source_kpi['revenue'].sort_values()
ax.barh(rev.index, rev.values/1e6, color=PALETTE[:len(rev)])
ax.set_xlabel('Revenue (₹M)')
ax.set_title('Revenue by Lead Source', fontweight='bold')

# 4. Lead-to-won rate by source
ax = axes[1, 0]
lw = source_kpi['lead_to_won'].sort_values()
ax.barh(lw.index, lw.values, color='#3B9AE1')
ax.set_xlabel('Lead-to-Won Rate (%)')
ax.set_title('Lead-to-Won Rate by Source', fontweight='bold')

# 5. Industry win rate
ax = axes[1, 1]
wr = industry_kpi['win_rate'].sort_values()
ax.barh(wr.index, wr.values, color='#6C5CE7')
ax.set_xlabel('Win Rate (%)')
ax.set_title('Win Rate by Industry', fontweight='bold')

# 6. Insight memo
ax = axes[1, 2]
ax.axis('off')
worst_stage = dropoff_df.loc[dropoff_df['rate'].idxmin()]
best_src = source_kpi['revenue'].idxmax()
best_ind = industry_kpi['revenue'].idxmax()
memo = f"""📋  INSIGHT MEMO

Biggest funnel leak:
  {worst_stage['from']} → {worst_stage['to']}
  Only {worst_stage['rate']:.0f}% convert
  ({worst_stage['lost']:,} leads lost here)

Best revenue source:
  → {best_src}
  (₹{source_kpi.loc[best_src,'revenue']/1e6:.1f}M total)

Best industry:
  → {best_ind}
  ({industry_kpi.loc[best_ind,'win_rate']:.1f}% win rate)

RECOMMENDATION:
Focus SDR effort on {worst_stage['to']}
stage nurturing. Prioritise
{best_src} & {best_ind}
for highest pipeline quality.
"""
ax.text(0.05, 0.95, memo, transform=ax.transAxes, va='top',
        fontsize=10, family='monospace',
        bbox=dict(boxstyle='round,pad=0.6', facecolor='#EAF3DE',
                  edgecolor='#3B6D11', alpha=0.9))

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}lead_funnel_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Dashboard saved → {OUTPUT_PATH}lead_funnel_dashboard.png")
print("Analysis complete ✓")
