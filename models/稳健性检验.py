"""
稳健性检验脚本（炜健框架）
============================
检验维度：
1. 调仓频率：1/3/5/10/20日
2. 多空比例：10%/20%/30%/40%/50%
3. 训练窗口：20/60/120/250/500日
4. 测试起点：2021/2022/2023/2024年
"""

import os
import json
import warnings
import bisect
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

warnings.filterwarnings("ignore")

rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "Microsoft YaHei"]
rcParams["axes.unicode_minus"] = False

# ======================== 路径 ========================
BASE_DIR = r"C:\Users\admin\Downloads\电力股预测 与 多空策略回测 论文"
DATA_DIR = os.path.join(BASE_DIR, "论文用数据", "processed")
BM_DIR = os.path.join(BASE_DIR, "论文用数据", "可用指标7：基准指数 沪深 300  申万公用事业801160  申万电力801161")
OUT_DIR = os.path.join(BASE_DIR, "稳健性检验")
os.makedirs(OUT_DIR, exist_ok=True)

# ======================== 因子列 ========================
FACTOR_COLS = [
    "amihud_illiq_20_adj", "atr_14_adj", "momentum_20_adj",
    "boll_bandwidth_adj", "ma5_dev_adj", "fin_receivable_turnover_adj",
    "dividend_yield_adj", "volume_adj", "turnover_adj", "vol_price_corr_20_adj"
]
LABEL_COL = "label_cc_5_raw"
COST_BUY = 0.00081
COST_SELL = 0.00131
RIDGE_ALPHA = 1.0


# ======================== 工具函数 ========================
class RidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.coef_ = None

    def fit(self, X, y):
        n, p = X.shape
        X_aug = np.column_stack([X, np.ones(n)])
        XtX = X_aug.T @ X_aug
        Xty = X_aug.T @ y
        reg_mat = np.eye(p + 1)
        reg_mat[-1, -1] = 0.0
        self.coef_ = np.linalg.solve(XtX + self.alpha * reg_mat, Xty)
        return self

    def predict(self, X):
        n = X.shape[0]
        X_aug = np.column_stack([X, np.ones(n)])
        return X_aug @ self.coef_


def run_single_test(df, benchmarks, test_name, params):
    """
    运行单组参数的回测
    params: dict with keys: train_window, rebalance_freq, long_short_pct, test_start_date
    """
    train_window = params["train_window"]
    rebalance_freq = params["rebalance_freq"]
    ls_pct = params["long_short_pct"]  # 多空比例，如0.2表示前20%多后20%空
    test_start = params["test_start_date"]
    val_window = 20  # 验证窗口固定
    predict_step = 5  # walk-forward步长固定

    stock_codes = sorted(df["stock_code"].unique())

    # ---------- 单股walk-forward预测 ----------
    all_predictions = {}
    all_actuals = {}

    for code in stock_codes:
        df_stock = df[df["stock_code"] == code].sort_values("trade_date").reset_index(drop=True)
        if len(df_stock) < train_window + val_window:
            continue

        X_raw = df_stock[FACTOR_COLS].values.copy()
        y_raw = df_stock[LABEL_COL].values.copy()
        dates = df_stock["trade_date"].values
        n = len(df_stock)

        # walk-forward划分
        wf_indices = []
        start = train_window
        while start + val_window <= n:
            wf_indices.append((max(0, start - train_window), start, start, min(n, start + val_window)))
            start += predict_step
            if start >= n:
                break

        all_preds = np.full(n, np.nan)
        all_true = np.full(n, np.nan)

        for tr_s, tr_e, val_s, val_e in wf_indices:
            if tr_e - tr_s < 10:
                continue

            X_train_raw = X_raw[tr_s:tr_e].copy()
            y_train_raw = y_raw[tr_s:tr_e].copy()
            X_val_raw = X_raw[val_s:val_e].copy()

            # 训练集均值填充
            train_mean = np.nanmean(X_train_raw, axis=0)
            train_mean[~np.isfinite(train_mean)] = 0.0
            for j in range(X_train_raw.shape[1]):
                nm = np.isnan(X_train_raw[:, j])
                if nm.any():
                    X_train_raw[nm, j] = train_mean[j]
            for j in range(X_val_raw.shape[1]):
                nm = np.isnan(X_val_raw[:, j])
                if nm.any():
                    X_val_raw[nm, j] = train_mean[j]

            # 去掉y为空的
            tv = np.isfinite(y_train_raw)
            if tv.sum() < 10:
                continue
            X_train = X_train_raw[tv]
            y_train = y_train_raw[tv]

            # 标准化（训练集fit）
            t_mean = np.mean(X_train, axis=0)
            t_std = np.std(X_train, axis=0, ddof=1)
            t_std[t_std < 1e-12] = 1.0
            X_train_s = (X_train - t_mean) / t_std
            X_val_s = (X_val_raw - t_mean) / t_std

            # Ridge
            model = RidgeRegression(alpha=RIDGE_ALPHA)
            model.fit(X_train_s, y_train)
            preds = model.predict(X_val_s)

            valid_len = len(preds)
            all_preds[val_s:val_s + valid_len] = preds
            all_true[val_s:val_s + valid_len] = y_raw[val_s:val_e]

        # 保存测试期数据
        valid_mask = np.isfinite(all_preds) & np.isfinite(all_true)
        for j in range(n):
            if valid_mask[j]:
                d_str = str(dates[j])[:10]
                if d_str < test_start:
                    continue
                if d_str not in all_predictions:
                    all_predictions[d_str] = {}
                    all_actuals[d_str] = {}
                all_predictions[d_str][code] = float(all_preds[j])
                all_actuals[d_str][code] = float(all_true[j])

    # ---------- 组合回测 ----------
    dates = sorted(all_predictions.keys())
    ls_rets_net = []
    rebalance_dates_out = []
    prev_long = set()
    prev_short = set()

    for i, date in enumerate(dates):
        if i % rebalance_freq != 0:
            continue

        preds_t = all_predictions.get(date, {})
        actuals_t = all_actuals.get(date, {})

        if len(preds_t) < 10:
            continue

        # 排序
        sorted_codes = sorted(preds_t.keys(), key=lambda c: preds_t[c])
        n_stocks = len(sorted_codes)
        n_ls = max(1, int(n_stocks * ls_pct))

        long_codes = set(sorted_codes[-n_ls:])
        short_codes = set(sorted_codes[:n_ls])

        long_ret = np.mean([actuals_t.get(c, np.nan) for c in long_codes if np.isfinite(actuals_t.get(c, np.nan))])
        short_ret = np.mean([actuals_t.get(c, np.nan) for c in short_codes if np.isfinite(actuals_t.get(c, np.nan))])
        ls_ret = (long_ret - short_ret) / 2

        # 交易成本
        cost = (COST_BUY + COST_SELL) / 2
        ls_ret_net = ls_ret - cost

        prev_long = long_codes
        prev_short = short_codes

        ls_rets_net.append(ls_ret_net)
        rebalance_dates_out.append(date)

    # ---------- 计算指标 ----------
    rets = np.array(ls_rets_net)
    rets = rets[np.isfinite(rets)]
    if len(rets) == 0:
        return None

    n = len(rets)
    total_ret = np.prod(1 + rets) - 1
    annual_ret = (1 + total_ret) ** (252 / (n * rebalance_freq)) - 1
    volatility = np.std(rets, ddof=1) * np.sqrt(252 / rebalance_freq)
    sharpe = annual_ret / volatility if volatility > 1e-12 else 0.0

    cum = np.cumprod(1 + rets)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd))
    calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    win_rate = float(np.mean(rets > 0))

    # IC
    ic_list = []
    for date in rebalance_dates_out:
        preds_t = all_predictions.get(date, {})
        actuals_t = all_actuals.get(date, {})
        if len(preds_t) < 5:
            continue
        codes = list(preds_t.keys())
        p = np.array([preds_t[c] for c in codes])
        a = np.array([actuals_t.get(c, np.nan) for c in codes])
        mask = np.isfinite(p) & np.isfinite(a)
        if mask.sum() < 5:
            continue
        ic_list.append(float(np.corrcoef(p[mask], a[mask])[0, 1]))

    ic_mean = float(np.mean(ic_list)) if ic_list else 0.0
    icir = float(np.mean(ic_list) / np.std(ic_list)) if len(ic_list) > 1 and np.std(ic_list) > 1e-12 else 0.0

    return {
        "test_name": test_name,
        "params": params,
        "total_return": float(total_ret),
        "annual_return": float(annual_ret),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
        "win_rate": win_rate,
        "ic_mean": ic_mean,
        "icir": icir,
        "n_periods": n,
        "n_stocks": len(stock_codes),
    }


def plot_robustness(all_results, test_dimension, x_label, title, filename):
    """绘制稳健性检验对比图"""
    names = [r["test_name"] for r in all_results]
    ann_rets = [r["annual_return"] * 100 for r in all_results]
    sharpes = [r["sharpe"] for r in all_results]
    max_dds = [abs(r["max_drawdown"]) * 100 for r in all_results]
    ic_means = [r["ic_mean"] for r in all_results]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # 年化收益
    ax = axes[0, 0]
    colors = ["#2A9D8F" if v >= 0 else "#E63946" for v in ann_rets]
    bars = ax.bar(names, ann_rets, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("年化收益 (%)")
    ax.set_xlabel(x_label)
    ax.set_title("年化收益")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, ann_rets):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.5 if val >= 0 else -2),
                f"{val:.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=8)

    # 夏普比率
    ax = axes[0, 1]
    colors = ["#2A9D8F" if v >= 0 else "#E63946" for v in sharpes]
    bars = ax.bar(names, sharpes, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("夏普比率")
    ax.set_xlabel(x_label)
    ax.set_title("夏普比率")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, sharpes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    # 最大回撤
    ax = axes[1, 0]
    bars = ax.bar(names, max_dds, color="#E63946", alpha=0.7, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("最大回撤 (%)")
    ax.set_xlabel(x_label)
    ax.set_title("最大回撤（绝对值）")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, max_dds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    # IC均值
    ax = axes[1, 1]
    colors = ["#2A9D8F" if v >= 0 else "#E63946" for v in ic_means]
    bars = ax.bar(names, ic_means, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("IC均值")
    ax.set_xlabel(x_label)
    ax.set_title("IC均值")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, ic_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 70)
    print("  稳健性检验（炜健框架 + Ridge）")
    print("=" * 70)

    # 加载数据
    print("\n[1/5] 加载数据...")
    df = pd.read_csv(os.path.join(DATA_DIR, "model_ready_10f.csv"))
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    print(f"  {len(df):,} 行, {df['stock_code'].nunique()} 只股票")

    benchmarks = {}  # 暂时不需要基准

    # 基准参数
    base_params = {
        "train_window": 60,
        "rebalance_freq": 5,
        "long_short_pct": 0.2,  # 20% = 五分组
        "test_start_date": "2023-01-01",
    }

    # ---------- 检验1：调仓频率 ----------
    print("\n[2/5] 检验1：调仓频率...")
    freq_tests = [
        ("1日", {**base_params, "rebalance_freq": 1}),
        ("3日", {**base_params, "rebalance_freq": 3}),
        ("5日(基准)", {**base_params, "rebalance_freq": 5}),
        ("10日", {**base_params, "rebalance_freq": 10}),
        ("20日", {**base_params, "rebalance_freq": 20}),
    ]
    freq_results = []
    for name, params in freq_tests:
        print(f"  运行: {name}...", end=" ", flush=True)
        res = run_single_test(df, benchmarks, name, params)
        if res:
            freq_results.append(res)
            print(f"年化={res['annual_return']*100:.1f}%, 夏普={res['sharpe']:.2f}")
        else:
            print("失败")

    # ---------- 检验2：多空比例 ----------
    print("\n[3/5] 检验2：多空比例...")
    pct_tests = [
        ("10%", {**base_params, "long_short_pct": 0.1}),
        ("20%(基准)", {**base_params, "long_short_pct": 0.2}),
        ("30%", {**base_params, "long_short_pct": 0.3}),
        ("40%", {**base_params, "long_short_pct": 0.4}),
        ("50%", {**base_params, "long_short_pct": 0.5}),
    ]
    pct_results = []
    for name, params in pct_tests:
        print(f"  运行: {name}...", end=" ", flush=True)
        res = run_single_test(df, benchmarks, name, params)
        if res:
            pct_results.append(res)
            print(f"年化={res['annual_return']*100:.1f}%, 夏普={res['sharpe']:.2f}")
        else:
            print("失败")

    # ---------- 检验3：训练窗口 ----------
    print("\n[4/5] 检验3：训练窗口...")
    window_tests = [
        ("20日", {**base_params, "train_window": 20}),
        ("60日(基准)", {**base_params, "train_window": 60}),
        ("120日", {**base_params, "train_window": 120}),
        ("250日", {**base_params, "train_window": 250}),
        ("500日", {**base_params, "train_window": 500}),
    ]
    window_results = []
    for name, params in window_tests:
        print(f"  运行: {name}...", end=" ", flush=True)
        res = run_single_test(df, benchmarks, name, params)
        if res:
            window_results.append(res)
            print(f"年化={res['annual_return']*100:.1f}%, 夏普={res['sharpe']:.2f}")
        else:
            print("失败")

    # ---------- 检验4：测试起点 ----------
    print("\n[5/5] 检验4：测试起点...")
    start_tests = [
        ("2021年", {**base_params, "test_start_date": "2021-01-01"}),
        ("2022年", {**base_params, "test_start_date": "2022-01-01"}),
        ("2023年(基准)", {**base_params, "test_start_date": "2023-01-01"}),
        ("2024年", {**base_params, "test_start_date": "2024-01-01"}),
    ]
    start_results = []
    for name, params in start_tests:
        print(f"  运行: {name}...", end=" ", flush=True)
        res = run_single_test(df, benchmarks, name, params)
        if res:
            start_results.append(res)
            print(f"年化={res['annual_return']*100:.1f}%, 夏普={res['sharpe']:.2f}")
        else:
            print("失败")

    # ---------- 生成图表 ----------
    print("\n生成图表...")

    plot_robustness(freq_results, "调仓频率", "调仓频率",
                    "稳健性检验1：不同调仓频率下的策略表现",
                    "01_robustness_frequency.png")
    print("  ✓ 01_robustness_frequency.png")

    plot_robustness(pct_results, "多空比例", "多空比例",
                    "稳健性检验2：不同多空比例下的策略表现",
                    "02_robustness_ls_pct.png")
    print("  ✓ 02_robustness_ls_pct.png")

    plot_robustness(window_results, "训练窗口", "训练窗口长度",
                    "稳健性检验3：不同训练窗口下的策略表现",
                    "03_robustness_train_window.png")
    print("  ✓ 03_robustness_train_window.png")

    plot_robustness(start_results, "测试起点", "测试起始年份",
                    "稳健性检验4：不同测试起点下的策略表现",
                    "04_robustness_test_start.png")
    print("  ✓ 04_robustness_test_start.png")

    # ---------- 保存汇总表 ----------
    all_summary = {
        "frequency": freq_results,
        "long_short_pct": pct_results,
        "train_window": window_results,
        "test_start": start_results,
    }

    with open(os.path.join(OUT_DIR, "robustness_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2, default=str)

    # 打印汇总表
    def print_table(title, results, key_param):
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"{'='*70}")
        print(f"{'参数':<15} {'年化收益':>10} {'夏普':>8} {'最大回撤':>10} {'IC均值':>8} {'ICIR':>8}")
        print("-" * 65)
        for r in results:
            print(f"{r['test_name']:<15} {r['annual_return']*100:>9.2f}% {r['sharpe']:>8.2f} "
                  f"{r['max_drawdown']*100:>9.2f}% {r['ic_mean']:>8.4f} {r['icir']:>8.3f}")

    print_table("稳健性检验1：调仓频率", freq_results, "rebalance_freq")
    print_table("稳健性检验2：多空比例", pct_results, "long_short_pct")
    print_table("稳健性检验3：训练窗口", window_results, "train_window")
    print_table("稳健性检验4：测试起点", start_results, "test_start_date")

    print(f"\n结果已保存至: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
