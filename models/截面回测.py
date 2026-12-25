"""
截面预测 + 多空策略回测（纯numpy版本）
模型: Ridge回归 + 等权因子打分
评估: IC, Rank IC, 多空组合收益, 夏普, 最大回撤
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
np.random.seed(42)

# ======================== 配置 ========================
DATA_PATH = r"c:\Users\admin\.trae-cn\attachments\6a8d65a43297b0f84bc729e6\e5b0ee15-3dfc-430c-b0c8-e9e0d5d6dbc1_5b0f8316-3d6d-448a-abf6-b18bd22a447a_model_ready_10f.csv"
OUT_DIR = r"c:\Users\admin\Downloads\电力股预测 与 多空策略回测 论文\截面回测结果"
os.makedirs(OUT_DIR, exist_ok=True)

LABEL_COL = "label_cc_5_raw"
FACTOR_COLS = [
    "amihud_illiq_20_adj", "atr_14_adj", "momentum_20_adj",
    "boll_bandwidth_adj", "ma5_dev_adj", "fin_receivable_turnover_adj",
    "dividend_yield_adj", "volume_adj", "turnover_adj", "vol_price_corr_20_adj"
]

TOP_RATIO = 0.3
BOTTOM_RATIO = 0.3
COST_RATE = 0.002
RETRAIN_FREQ = 22  # 每22个交易日重训一次


# ======================== 工具函数 ========================
class SimpleScaler:
    """简易z-score标准化"""
    def fit(self, X):
        self.mean_ = np.nanmean(X, axis=0)
        self.std_ = np.nanstd(X, axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


class RidgeRegression:
    """纯numpy实现Ridge回归"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        # X: (n_samples, n_features), y: (n_samples,)
        n, p = X.shape
        # 添加截距项
        X_aug = np.column_stack([X, np.ones(n)])
        # (X'X + λI)^{-1} X'y
        XtX = X_aug.T @ X_aug
        Xty = X_aug.T @ y
        # 正则化矩阵（不对截距项正则化）
        reg_mat = np.eye(p + 1)
        reg_mat[-1, -1] = 0.0
        self.coef_ = np.linalg.solve(XtX + self.alpha * reg_mat, Xty)
        return self

    def predict(self, X):
        n = X.shape[0]
        X_aug = np.column_stack([X, np.ones(n)])
        return X_aug @ self.coef_


def calc_ic(pred, true):
    mask = np.isfinite(pred) & np.isfinite(true)
    if mask.sum() < 5:
        return np.nan
    return float(np.corrcoef(pred[mask], true[mask])[0, 1])


def calc_rank_ic(pred, true):
    mask = np.isfinite(pred) & np.isfinite(true)
    if mask.sum() < 5:
        return np.nan
    return float(stats.spearmanr(pred[mask], true[mask])[0])


def calc_metrics(nav_series, freq=252):
    nav = np.asarray(nav_series, dtype=np.float64)
    rets = np.diff(nav) / nav[:-1]
    total_ret = nav[-1] / nav[0] - 1
    annual_ret = (1 + total_ret) ** (freq / max(len(rets), 1)) - 1
    vol = np.std(rets, ddof=1) * np.sqrt(freq) if len(rets) > 1 else 0
    sharpe = annual_ret / vol if vol > 1e-12 else 0
    cum_max = np.maximum.accumulate(nav)
    drawdown = (nav - cum_max) / cum_max
    max_dd = float(np.min(drawdown))
    calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0
    win_rate = (rets > 0).mean() if len(rets) > 0 else 0
    neg_rets = rets[rets < 0]
    sortino = annual_ret / (np.std(neg_rets, ddof=1) * np.sqrt(freq)) if len(neg_rets) > 1 else 0
    return {
        "total_return": float(total_ret),
        "annual_return": float(annual_ret),
        "volatility": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
        "sortino": float(sortino),
        "win_rate": float(win_rate),
        "n_days": len(rets),
    }


# ======================== 主流程 ========================
print("=" * 70)
print("截面预测 + 多空策略回测（Ridge + 等权因子）")
print("=" * 70)

# 1. 加载数据
print("\n[1/6] 加载数据...")
df = pd.read_csv(DATA_PATH)
df["trade_date"] = pd.to_datetime(df["trade_date"])
df = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
print(f"  总行数: {len(df):,}")
print(f"  股票数: {df['stock_code'].nunique()}")
print(f"  日期范围: {df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")
print(f"  因子数: {len(FACTOR_COLS)}")

# 2. 清洗缺失值
print("\n[2/6] 清洗缺失值...")
before = len(df)
df = df.dropna(subset=FACTOR_COLS + [LABEL_COL]).reset_index(drop=True)
print(f"  删除缺失: {before:,} → {len(df):,} (删除{before-len(df):,}行)")

# 3. 获取交易日列表
all_dates = sorted(df["trade_date"].unique())
print(f"  有效交易日: {len(all_dates)}天")

test_dates = df[df["split"] == "test"]["trade_date"].unique()
test_start = pd.Timestamp(sorted(test_dates)[0])
print(f"  测试期起始: {test_start.date()}")

# 4. 滚动训练 + 预测
print(f"\n[3/6] 滚动训练预测 (每{RETRAIN_FREQ}天重训)...")

models = {"Ridge": {}, "EqualWeight": {}}
predictions = {name: [] for name in models}

test_date_indices = [i for i, d in enumerate(all_dates) if d >= test_start]
print(f"  测试日数: {len(test_date_indices)}天")

retrain_count = 0
last_train_end_idx = -1

for idx in test_date_indices:
    date = all_dates[idx]

    if (idx - last_train_end_idx) >= RETRAIN_FREQ or last_train_end_idx < 0:
        train_end_idx = idx - 1
        train_end_date = all_dates[train_end_idx]
        train_df = df[df["trade_date"] <= train_end_date]

        X_train = train_df[FACTOR_COLS].values.astype(np.float64)
        y_train = train_df[LABEL_COL].values.astype(np.float64)

        scaler = SimpleScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        ridge = RidgeRegression(alpha=1.0)
        ridge.fit(X_train_scaled, y_train)
        models["Ridge"][date] = (ridge, scaler)
        models["EqualWeight"][date] = scaler

        retrain_count += 1
        last_train_end_idx = idx
        if retrain_count % 10 == 0:
            print(f"    已重训{retrain_count}次, 当前日期: {date.date()}")

    latest_train_date = max(d for d in models["Ridge"].keys() if d <= date)

    day_df = df[df["trade_date"] == date].copy()
    if len(day_df) < 30:
        continue

    X_day = day_df[FACTOR_COLS].values.astype(np.float64)
    scaler = models["EqualWeight"][latest_train_date]
    X_day_scaled = scaler.transform(X_day)

    # Ridge预测
    ridge, _ = models["Ridge"][latest_train_date]
    ridge_pred = ridge.predict(X_day_scaled)
    predictions["Ridge"].append({
        "date": date, "stock_code": day_df["stock_code"].values,
        "pred": ridge_pred, "true": day_df[LABEL_COL].values
    })

    # 等权因子打分
    ew_pred = np.nanmean(X_day_scaled, axis=1)
    predictions["EqualWeight"].append({
        "date": date, "stock_code": day_df["stock_code"].values,
        "pred": ew_pred, "true": day_df[LABEL_COL].values
    })

print(f"  重训次数: {retrain_count}次")

# 5. 计算IC和回测
print(f"\n[4/6] 计算IC和多空回测...")

results = {}

for model_name, pred_list in predictions.items():
    daily_ic = []
    daily_rank_ic = []
    daily_ls_rets = []
    daily_long_rets = []
    daily_short_rets = []
    dates_arr = []

    for item in pred_list:
        pred = item["pred"]
        true = item["true"]
        date = item["date"]

        ic_val = calc_ic(pred, true)
        ric_val = calc_rank_ic(pred, true)
        daily_ic.append(ic_val)
        daily_rank_ic.append(ric_val)
        dates_arr.append(date)

        n = len(pred)
        n_long = max(1, int(n * TOP_RATIO))
        n_short = max(1, int(n * BOTTOM_RATIO))

        rank = np.argsort(pred)
        long_idx = rank[-n_long:]
        short_idx = rank[:n_short]

        long_ret = np.nanmean(true[long_idx])
        short_ret = np.nanmean(true[short_idx])
        ls_ret = long_ret - short_ret

        daily_long_rets.append(long_ret)
        daily_short_rets.append(short_ret)
        daily_ls_rets.append(ls_ret)

    ic_arr = np.array(daily_ic)
    ric_arr = np.array(daily_rank_ic)
    ic_mean = np.nanmean(ic_arr)
    ic_std = np.nanstd(ic_arr)
    icir = ic_mean / ic_std if ic_std > 1e-12 else 0
    ic_win = np.nanmean(ic_arr > 0)
    ric_mean = np.nanmean(ric_arr)
    ric_std = np.nanstd(ric_arr)
    ricir = ric_mean / ric_std if ric_std > 1e-12 else 0

    # 净值计算：5日收益/5近似日收益（简化处理）
    ls_rets_arr = np.array(daily_ls_rets)
    daily_approx = ls_rets_arr / 5
    nav = [1.0]
    for r in daily_approx:
        if np.isfinite(r):
            nav.append(nav[-1] * (1 + r))
        else:
            nav.append(nav[-1])
    nav = np.array(nav)

    metrics = calc_metrics(nav)
    metrics.update({
        "ic_mean": float(ic_mean),
        "ic_std": float(ic_std),
        "icir": float(icir),
        "ic_win_rate": float(ic_win),
        "rank_ic_mean": float(ric_mean),
        "rank_icir": float(ricir),
    })

    results[model_name] = {
        "metrics": metrics,
        "daily_ic": [float(x) if np.isfinite(x) else None for x in daily_ic],
        "daily_rank_ic": [float(x) if np.isfinite(x) else None for x in daily_rank_ic],
        "dates": [str(d)[:10] for d in dates_arr],
        "nav": [float(x) for x in nav],
        "daily_ls_return": [float(x) if np.isfinite(x) else None for x in daily_ls_rets],
        "daily_long_return": [float(x) if np.isfinite(x) else None for x in daily_long_rets],
        "daily_short_return": [float(x) if np.isfinite(x) else None for x in daily_short_rets],
    }

    print(f"\n  --- {model_name} ---")
    print(f"  IC均值: {ic_mean:.4f}  ICIR: {icir:.4f}  IC胜率: {ic_win:.1%}")
    print(f"  Rank IC: {ric_mean:.4f}  Rank ICIR: {ricir:.4f}")
    print(f"  年化收益: {metrics['annual_return']:.2%}  夏普: {metrics['sharpe']:.2f}  最大回撤: {metrics['max_drawdown']:.2%}")
    print(f"  卡玛: {metrics['calmar']:.2f}  索提诺: {metrics['sortino']:.2f}  日胜率: {metrics['win_rate']:.1%}")


# 6. 保存结果
print(f"\n[5/6] 保存结果...")

summary_rows = []
for name, res in results.items():
    m = res["metrics"]
    summary_rows.append({
        "模型": name,
        "IC均值": f"{m['ic_mean']:.4f}",
        "ICIR": f"{m['icir']:.4f}",
        "IC胜率": f"{m['ic_win_rate']:.1%}",
        "RankIC均值": f"{m['rank_ic_mean']:.4f}",
        "RankICIR": f"{m['rank_icir']:.4f}",
        "年化收益": f"{m['annual_return']:.2%}",
        "夏普比率": f"{m['sharpe']:.2f}",
        "最大回撤": f"{m['max_drawdown']:.2%}",
        "卡玛比率": f"{m['calmar']:.2f}",
        "索提诺": f"{m['sortino']:.2f}",
        "日胜率": f"{m['win_rate']:.1%}",
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False, encoding="utf-8-sig")
print(summary_df.to_string(index=False))

with open(os.path.join(OUT_DIR, "full_results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# 7. 可视化
print(f"\n[6/6] 生成可视化...")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = ["#4C72B0", "#DD8452", "#55A467"]

    # 图1: 多空净值曲线
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (name, res) in enumerate(results.items()):
        nav_plot = res["nav"][1:]
        n_dates = len(res["dates"])
        step = max(1, n_dates // 12)
        ax.plot(res["dates"], nav_plot, label=name, linewidth=1.5, color=colors[i])
    ax.set_title("多空策略净值曲线（等权重）", fontsize=14)
    ax.set_xlabel("日期")
    ax.set_ylabel("净值（初始=1）")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, n_dates, step))
    ax.set_xticklabels([res["dates"][i] for i in range(0, n_dates, step)], rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "nav_curve.png"), dpi=150)
    plt.close()

    # 图2: IC时序图
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for i, (name, res) in enumerate(results.items()):
        ic_series = pd.Series(res["daily_ic"]).rolling(20, min_periods=5).mean()
        axes[0].plot(res["dates"], ic_series, label=name, linewidth=1.2, color=colors[i])
        ric_series = pd.Series(res["daily_rank_ic"]).rolling(20, min_periods=5).mean()
        axes[1].plot(res["dates"], ric_series, label=name, linewidth=1.2, color=colors[i])

    axes[0].set_title("IC时序（20日滚动平均）", fontsize=13)
    axes[0].axhline(0, color="black", linestyle="--", alpha=0.5)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(range(0, n_dates, step))
    axes[0].set_xticklabels([res["dates"][i] for i in range(0, n_dates, step)], rotation=45, ha="right")

    axes[1].set_title("Rank IC时序（20日滚动平均）", fontsize=13)
    axes[1].axhline(0, color="black", linestyle="--", alpha=0.5)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(range(0, n_dates, step))
    axes[1].set_xticklabels([res["dates"][i] for i in range(0, n_dates, step)], rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ic_timeseries.png"), dpi=150)
    plt.close()

    # 图3: 指标对比柱状图
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    model_names = list(results.keys())

    plot_configs = [
        ("IC均值", "ic_mean", axes[0, 0]),
        ("ICIR", "icir", axes[0, 1]),
        ("夏普比率", "sharpe", axes[1, 0]),
        ("年化收益", "annual_return", axes[1, 1]),
    ]

    for title, key, ax in plot_configs:
        values = [results[n]["metrics"][key] for n in model_names]
        bars = ax.bar(model_names, values, color=colors[:len(model_names)])
        ax.set_title(title, fontsize=12)
        ax.grid(True, alpha=0.3, axis="y")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "metrics_comparison.png"), dpi=150)
    plt.close()

    # 图4: 年度收益热力图
    print("\n  年度收益:")
    year_data = {}
    for name, res in results.items():
        nav_df = pd.DataFrame({"date": pd.to_datetime(res["dates"]), "nav": res["nav"][1:]})
        nav_df["year"] = nav_df["date"].dt.year
        yearly = nav_df.groupby("year")["nav"].last() / nav_df.groupby("year")["nav"].first() - 1
        year_data[name] = yearly
        print(f"    {name}:", {int(y): f"{v:.1%}" for y, v in yearly.items()})

    # 画年度收益柱状图
    fig, ax = plt.subplots(figsize=(12, 5))
    years = sorted(list(year_data.values())[0].index)
    x = np.arange(len(years))
    width = 0.35
    for i, (name, yret) in enumerate(year_data.items()):
        vals = [yret.get(y, 0) for y in years]
        ax.bar(x + i * width, vals, width, label=name, color=colors[i])
    ax.set_title("各年度多空收益", fontsize=13)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels([str(int(y)) for y in years])
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "yearly_returns.png"), dpi=150)
    plt.close()

    print("  图表已保存")

except Exception as e:
    import traceback
    print(f"  可视化跳过: {e}")
    traceback.print_exc()


print(f"\n{'=' * 70}")
print("完成！结果保存在:", OUT_DIR)
print(f"  - model_comparison.csv   模型对比汇总表")
print(f"  - full_results.json      详细结果")
print(f"  - nav_curve.png         净值曲线")
print(f"  - ic_timeseries.png     IC时序图")
print(f"  - metrics_comparison.png 指标对比图")
print(f"  - yearly_returns.png    年度收益图")
print("=" * 70)
