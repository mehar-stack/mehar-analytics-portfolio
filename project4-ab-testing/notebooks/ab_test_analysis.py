"""
A/B Test Analysis — Ad Campaign Variant Testing
Author: Mehar Kaleel | Business & Marketing Data Analyst
Dataset: 10,000 users split equally between Variant A (control) and B (treatment)

Business Question:
  Does Variant B's new ad creative produce a statistically significant
  improvement in conversion rate — and is the revenue uplift meaningful?
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

DATA_PATH   = '../data/ab_test_data.csv'
OUTPUT_PATH = '../output/'

plt.rcParams.update({
    'figure.facecolor':'white','axes.facecolor':'#FAFAFA',
    'axes.grid':True,'grid.alpha':0.3,
    'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
})

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("A/B TEST ANALYSIS — AD CAMPAIGN VARIANT")
print("=" * 60)

# ── Summary stats ─────────────────────────────────────────────────────────────
summary = (
    df.groupby('variant')
      .agg(users=('user_id','count'),
           conversions=('converted','sum'),
           total_revenue=('revenue','sum'))
      .assign(conv_rate=lambda x: (x.conversions/x.users*100).round(3),
              avg_revenue_per_user=lambda x: (x.total_revenue/x.users).round(2),
              avg_order_value=lambda x: (x.total_revenue/x.conversions.replace(0,np.nan)).round(2))
)
print("\n── Summary by Variant ──")
print(summary.to_string())

# ── Two-proportion z-test ─────────────────────────────────────────────────────
a = df[df['variant']=='A']
b = df[df['variant']=='B']
n_a, n_b   = len(a), len(b)
conv_a, conv_b = a['converted'].sum(), b['converted'].sum()
rate_a, rate_b = conv_a/n_a, conv_b/n_b

# Pooled proportion
p_pool = (conv_a + conv_b) / (n_a + n_b)
se     = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
z_stat = (rate_b - rate_a) / se
p_val  = 1 - stats.norm.cdf(z_stat)   # one-tailed
ci_95  = 1.96 * se

uplift_abs = (rate_b - rate_a) * 100
uplift_rel = (rate_b - rate_a) / rate_a * 100

print("\n── Statistical Significance Test ──")
print(f"Variant A conversion rate : {rate_a*100:.3f}%")
print(f"Variant B conversion rate : {rate_b*100:.3f}%")
print(f"Absolute uplift           : {uplift_abs:+.3f}%")
print(f"Relative uplift           : {uplift_rel:+.1f}%")
print(f"Z-statistic               : {z_stat:.4f}")
print(f"P-value (one-tailed)      : {p_val:.4f}")
print(f"95% CI margin             : ±{ci_95*100:.3f}%")
significant = p_val < 0.05
print(f"Statistically significant : {'✓ YES (p < 0.05)' if significant else '✗ NO (p ≥ 0.05)'}")

# ── Revenue impact ────────────────────────────────────────────────────────────
rev_a = a['revenue'].sum()
rev_b = b['revenue'].sum()
rev_uplift = rev_b - rev_a
projected_annual = rev_uplift * 12
print(f"\n── Revenue Impact ──")
print(f"Variant A revenue : ₹{rev_a:,.0f}")
print(f"Variant B revenue : ₹{rev_b:,.0f}")
print(f"Monthly uplift    : ₹{rev_uplift:,.0f}")
print(f"Projected annual  : ₹{projected_annual:,.0f}")

# ── Segment breakdown ─────────────────────────────────────────────────────────
seg = (
    df.groupby(['variant','age_group'])
      .agg(users=('user_id','count'), conv=('converted','sum'))
      .assign(rate=lambda x: (x.conv/x.users*100).round(2))
      .reset_index()
)

device_seg = (
    df.groupby(['variant','device'])
      .agg(users=('user_id','count'), conv=('converted','sum'))
      .assign(rate=lambda x: (x.conv/x.users*100).round(2))
      .reset_index()
)

# ── Visualisations ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('A/B Test Analysis — Ad Campaign Variant Testing\nMehar Kaleel — Marketing Analytics Portfolio',
             fontsize=14, fontweight='bold')

colors = {'A':'#6C5CE7','B':'#00B894'}

# 1. Conversion rate comparison
ax = axes[0, 0]
bars = ax.bar(['Variant A\n(Control)','Variant B\n(Treatment)'],
               [rate_a*100, rate_b*100], color=[colors['A'],colors['B']], width=0.5)
ax.set_ylabel('Conversion Rate (%)')
ax.set_title('Conversion Rate: A vs B', fontweight='bold')
for bar, val in zip(bars, [rate_a*100, rate_b*100]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
            f'{val:.2f}%', ha='center', fontsize=12, fontweight='bold')
if significant:
    ax.text(0.5, max(rate_a, rate_b)*100+0.3, '★ Statistically Significant',
            ha='center', transform=ax.transAxes, color='#E84855', fontsize=10)

# 2. Revenue comparison
ax = axes[0, 1]
bars2 = ax.bar(['Variant A','Variant B'], [rev_a/1e6, rev_b/1e6],
               color=[colors['A'],colors['B']], width=0.5)
ax.set_ylabel('Revenue (₹M)')
ax.set_title('Total Revenue: A vs B', fontweight='bold')
for bar, val in zip(bars2, [rev_a/1e6, rev_b/1e6]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            f'₹{val:.2f}M', ha='center', fontsize=11, fontweight='bold')

# 3. Confidence interval visualisation
ax = axes[0, 2]
diff = rate_b - rate_a
ax.barh(['Conversion\nRate Difference'], [diff*100], xerr=[ci_95*100],
        color='#185FA5', ecolor='#E84855', capsize=8, height=0.3)
ax.axvline(0, color='black', linewidth=1.2, linestyle='--')
ax.set_xlabel('Difference in Conversion Rate (pp)')
ax.set_title(f'95% Confidence Interval\n({"Significant ✓" if significant else "Not Significant ✗"})',
             fontweight='bold')

# 4. Conversion by age group
ax = axes[1, 0]
for variant, grp in seg.groupby('variant'):
    ax.plot(grp['age_group'], grp['rate'], marker='o', linewidth=2,
            label=f'Variant {variant}', color=colors[variant])
ax.set_ylabel('Conversion Rate (%)')
ax.set_xlabel('Age Group')
ax.set_title('Conversion Rate by Age Group', fontweight='bold')
ax.legend()

# 5. Device comparison
ax = axes[1, 1]
pivot = device_seg.pivot(index='device', columns='variant', values='rate')
x = np.arange(len(pivot))
width = 0.35
ax.bar(x - width/2, pivot['A'], width, label='Variant A', color=colors['A'])
ax.bar(x + width/2, pivot['B'], width, label='Variant B', color=colors['B'])
ax.set_xticks(x)
ax.set_xticklabels(pivot.index)
ax.set_ylabel('Conversion Rate (%)')
ax.set_title('Conversion Rate by Device', fontweight='bold')
ax.legend()

# 6. Insight memo
ax = axes[1, 2]
ax.axis('off')
memo = f"""📋  INSIGHT MEMO

Test: Variant B ad creative vs
      Variant A (control)
Users per variant: {n_a:,} / {n_b:,}

Results:
  A conv rate: {rate_a*100:.2f}%
  B conv rate: {rate_b*100:.2f}%
  Uplift     : {uplift_rel:+.1f}% relative

Statistical test:
  Z = {z_stat:.2f}, p = {p_val:.4f}
  {"✓ SIGNIFICANT at 95% CI" if significant else "✗ Not significant"}

Revenue impact:
  Monthly uplift: ₹{rev_uplift:,.0f}
  Annual uplift : ₹{projected_annual:,.0f}

RECOMMENDATION:
{"→ ROLL OUT Variant B globally." if significant else "→ Extend test duration."}
{"  Estimated +₹" + f"{projected_annual/1e6:.1f}M annual uplift." if significant else "  Insufficient evidence."}
"""
ax.text(0.05, 0.95, memo, transform=ax.transAxes, va='top',
        fontsize=10, family='monospace',
        bbox=dict(boxstyle='round,pad=0.6',
                  facecolor='#EAF3DE' if significant else '#FAEEDA',
                  edgecolor='#3B6D11' if significant else '#854F0B', alpha=0.9))

plt.tight_layout()
plt.savefig(f'{OUTPUT_PATH}ab_test_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✓ Dashboard saved → {OUTPUT_PATH}ab_test_dashboard.png")
print("Analysis complete ✓")
