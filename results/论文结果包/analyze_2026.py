import pandas as pd, numpy as np

df = pd.read_csv(r'C:\Users\admin\Downloads\电力股预测 与 多空策略回测 论文\论文用数据\processed\model_ready_10f.csv')
df['trade_date'] = pd.to_datetime(df['trade_date'])
df['stock_code'] = df['stock_code'].astype(str).str.zfill(6)

lab = 'label_cc_5_raw'
if lab not in df.columns:
    print("Columns:", [c for c in df.columns if 'label' in c.lower()])
    lab = [c for c in df.columns if 'label' in c.lower()][0]
    print(f"Using label: {lab}")

# 2026 data
d26 = df[df['trade_date'] >= '2026-01-01']
d25 = df[(df['trade_date'] >= '2025-01-01') & (df['trade_date'] < '2026-01-01')]
d24 = df[(df['trade_date'] >= '2024-01-01') & (df['trade_date'] < '2025-01-01')]
d23 = df[df['trade_date'].between('2023-01-01','2024-01-01')]

print("=== Sample sizes ===")
print(f"2023: {len(d23)} rows, {d23['stock_code'].nunique()} stocks")
print(f"2024: {len(d24)} rows, {d24['stock_code'].nunique()} stocks")
print(f"2025: {len(d25)} rows, {d25['stock_code'].nunique()} stocks")
print(f"2026: {len(d26)} rows, {d26['stock_code'].nunique()} stocks")

print("\n=== Cross-sectional dispersion by year ===")
for year, d in [("2023", d23), ("2024", d24), ("2025", d25), ("2026", d26)]:
    disp = d.groupby('trade_date')[lab].agg(['mean', 'std'])
    print(f"{year}: avg cross-sec std={disp['std'].mean():.4f}, avg |mean return|={disp['mean'].abs().mean():.4f}")

print("\n=== Q5-Q1 spread by year ===")
def q5_q1(g):
    q = g[lat].quantile([0.2, 0.8]) if 'lat' in dir() else g[lab].quantile([0.2, 0.8])
    return q.iloc[1] - q.iloc[0]

for year, d in [("2023", d23), ("2024", d24), ("2025", d25), ("2026", d26)]:
    spread = d.groupby('trade_date').apply(lambda g: g[lab].quantile(0.8) - g[lab].quantile(0.2))
    print(f"{year}: avg Q5-Q1 spread={spread.mean():.4f}")

# Factor values during surge vs non-surge
print("\n=== Factor values: 2026 surge period (Mar-Jul) vs Jan-Feb ===")
factors = [c for c in df.columns if '_adj' in c and 'label' not in c.lower()]
if not factors:
    factors = ['amihud_illiq_20_adj','atr_14_adj','momentum_20_adj','boll_bandwidth_adj',
               'ma5_dev_adj','fin_receivable_turnover_adj','dividend_yield_adj',
               'volume_adj','turnover_adj','vol_price_corr_20_adj']
    factors = [f for f in factors if f in df.columns]

d26_surge = df[(df['trade_date'] >= '2026-03-01') & (df['trade_date'] <= '2026-07-31')]
d26_pre = df[(df['trade_date'] >= '2026-01-01') & (df['trade_date'] < '2026-03-01')]
d25_all = df[(df['trade_date'] >= '2025-01-01') & (df['trade_date'] < '2026-01-01')]

print(f"\nSurge period (Mar-Jul 2026): {len(d26_surge)} rows")
print(f"Pre-surge (Jan-Feb 2026): {len(d26_pre)} rows")
print(f"2025 full: {len(d25_all)} rows")

for f in factors[:5]:
    print(f"\n  {f}:")
    print(f"    2025 avg={d25_all[f].mean():.4f}, std={d25_all[f].std():.4f}")
    print(f"    2026 pre avg={d26_pre[f].mean():.4f}, std={d26_pre[f].std():.4f}")
    print(f"    2026 surge avg={d26_surge[f].mean():.4f}, std={d26_surge[f].std():.4f}")

# Cross-sectional std of factors
print("\n=== Cross-sectional factor dispersion (std across stocks) ===")
for f in factors[:5]:
    cs25 = d25_all.groupby('trade_date')[f].std().mean()
    cs_surge = d26_surge.groupby('trade_date')[f].std().mean()
    cs_pre = d26_pre.groupby('trade_date')[f].std().mean()
    print(f"  {f}: 2025={cs25:.4f} | 2026JanFeb={cs_pre:.4f} | 2026MarJul={cs_surge:.4f}")

# Actual stock returns in surge periods
print("\n=== Stock return distribution during surge periods ===")
surge_dates = ['2026-03-20','2026-03-27','2026-04-20','2026-05-14','2026-06-04','2026-07-10']
for d in surge_dates:
    sub = df[df['trade_date'] == d]
    if len(sub) > 0:
        q1 = sub[lab].quantile(0.2)
        q5 = sub[lab].quantile(0.8)
        print(f"  {d}: n={len(sub)}, mean={sub[lab].mean():.4f}, Q1={q1:.4f}, Q5={q5:.4f}, spread={q5-q1:.4f}")
