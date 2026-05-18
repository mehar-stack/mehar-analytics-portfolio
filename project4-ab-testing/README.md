# Project 4 — A/B Test Analysis: Ad Campaign Variant

## Business Question
Does Variant B's new ad creative produce a statistically significant improvement in conversion rate?

## Dataset
10,000 users · 50/50 split · Variant A (control) vs Variant B (treatment)

## Statistical Test
Two-proportion z-test (one-tailed, α = 0.05)

## Results
| Metric | Variant A | Variant B |
|--------|-----------|-----------|
| Users | 4,994 | 5,006 |
| Conversion rate | 4.65% | 4.99% |
| Relative uplift | — | +7.5% |
| P-value | — | 0.208 |
| Significant? | — | ✗ No |

## Finding
Variant B shows a **+7.5% relative uplift** but does not reach statistical significance (p=0.208). The projected annual revenue uplift is ₹555K if the trend holds.

## Recommendation
Extend the test to ~25,000 users per variant to achieve 80% statistical power. Do not roll out yet.

## Tools
`Python` · `scipy` · `pandas` · `matplotlib`
