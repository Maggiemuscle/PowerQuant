"""
电力股组合回测（炜健框架 + 关键修复版）
====================================
保持炜健的整体框架：
- 单股walk-forward预测 → 截面排序 → 五分组组合
- 训练窗口60天，验证窗口20天，步长5天
- 每5个交易日调仓
- 五等分组合（Q5多Q1空）
- 交易成本：买入0.081%，卖出0.131%
- 基准：沪深300、申万电力、申万公用事业

关键修复（仅修复致命错误）：
1. ✅ 标准化：每个fold内fit，不用全量数据（消除前视偏差）
2. ✅ 缺失值：每个fold用训练集均值填充（消除前视偏差）

模型替换：
- 原LSTM → Ridge回归（环境无PyTorch）
- 原LightGBM → Ridge回归（环境无LightGBM）
- 保持单股独立预测的框架不变
"""

import os
import json
import warnings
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

# ======================== 路径配置 ========================
BASE_DIR = r"C:\Users\admin\Downloads\电力股预测 与 多空策略回测 论文"
DATA_DIR = os.path.join(BASE_DIR, "论文用数据", "processed")
BM_DIR = os.path.join(BASE_DIR, "论文用数据", "可用指标7：基准指数 沪深 300  申万公用事业801160  申万电力801161")
STOCK_DATA_DIR = os.path.join(BASE_DIR, "炜健版", "数据源整合备份", "数据源整合备份", "01_StockData", "Daily")
OUT_DIR = os.path.join(BASE_DIR, "炜健框架_修复版")
os.makedirs(OUT_DIR, exist_ok=True)

# ======================== 参数配置（完全按炜健） ========================
TARGET = "label_cc_5_raw"     # 预测目标（5日收益）
TRAIN_WINDOW = 60             # 训练窗口（交易日）
VAL_WINDOW = 20               # 验证窗口（交易日）
PREDICT_HORIZON = 5           # 预测步长
REBALANCE_FREQ = 5            # 调仓频率（交易日）
MIN_SAMPLES = 10              # 最少样本数
COST_BUY = 0.00081            # 买入成本
COST_SELL = 0.00131           # 卖出成本
INITIAL_CAPITAL = 1_000_000   # 初始资金
N_GROUPS = 5                  # 五等分
RIDGE_ALPHA = 1.0             # Ridge正则化参数

# 10个因子（你的数据）
FACTOR_COLS = [
    "amihud_illiq_20_adj", "atr_14_adj", "momentum_20_adj",
    "boll_bandwidth_adj", "ma5_dev_adj", "fin_receivable_turnover_adj",
    "dividend_yield_adj", "volume_adj", "turnover_adj", "vol_price_corr_20_adj"
]

TEST_START_DATE = "2023-01-01"  # 测试期起点


# ======================== 工具函数 ========================
class RidgeRegression:
    """纯numpy实现Ridge回归"""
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


def walk_forward_indices(n, train_window=TRAIN_WINDOW, val_window=VAL_WINDOW, step=PREDICT_HORIZON):
    """
    walk-forward划分（完全按炜健的逻辑）
    返回 [(train_start, train_end, val_start, val_end), ...]
    """
    indices = []
    start = train_window  # 从train_window开始
    if start + val_window > n:
        return indices
    while True:
        train_start = max(0, start - train_window)
        train_end = start
        val_start = start
        val_end = min(n, start + val_window)
        if val_start >= n:
            break
        indices.append((train_start, train_end, val_start, val_end))
        start += step
        if start >= n:
            break
    return indices


def ic(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return 0.0
    return float(np.corrcoef(x[mask], y[mask])[0, 1]) if mask.sum() > 1 else 0.0


def rank_ic(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return 0.0
    return float(stats.spearmanr(x[mask], y[mask])[0]) if mask.sum() > 1 else 0.0


# ======================== 单股预测（按炜健框架） ========================
def predict_single_stock(stock_code, df_stock):
    """
    对单只股票做walk-forward预测
    关键修复：每个fold内部做标准化和缺失值填充，不用未来信息
    """
    stock_code = str(stock_code).zfill(6)
    df = df_stock.sort_values("trade_date").reset_index(drop=True)

    if len(df) < TRAIN_WINDOW + VAL_WINDOW:
        return np.array([]), np.array([]), np.array([])

    X_raw = df[FACTOR_COLS].values.copy()
    y_raw = df[TARGET].values.copy()
    dates = df["trade_date"].values

    n = len(df)
    wf_indices = walk_forward_indices(n)

    all_preds = np.full(n, np.nan)
    all_true = np.full(n, np.nan)

    for fold_idx, (tr_s, tr_e, val_s, val_e) in enumerate(wf_indices, 1):
        train_size = tr_e - tr_s
        if train_size < MIN_SAMPLES:
            continue

        X_train_raw = X_raw[tr_s:tr_e].copy()
        y_train_raw = y_raw[tr_s:tr_e].copy()
        X_val_raw = X_raw[val_s:val_e].copy()
        y_val_raw = y_raw[val_s:val_e].copy()

        # ===== 关键修复1：缺失值只用训练集均值填充 =====
        train_mean = np.nanmean(X_train_raw, axis=0)
        # 处理全NaN的列
        train_mean[~np.isfinite(train_mean)] = 0.0

        for j in range(X_train_raw.shape[1]):
            nan_mask = np.isnan(X_train_raw[:, j])
            if nan_mask.any():
                X_train_raw[nan_mask, j] = train_mean[j]

        for j in range(X_val_raw.shape[1]):
            nan_mask = np.isnan(X_val_raw[:, j])
            if nan_mask.any():
                X_val_raw[nan_mask, j] = train_mean[j]

        # 去掉y为空的训练样本
        train_valid = np.isfinite(y_train_raw)
        if train_valid.sum() < MIN_SAMPLES:
            continue

        X_train = X_train_raw[train_valid]
        y_train = y_train_raw[train_valid]

        # ===== 关键修复2：标准化只用训练集fit =====
        train_mean_s = np.mean(X_train, axis=0)
        train_std_s = np.std(X_train, axis=0, ddof=1)
        train_std_s[train_std_s < 1e-12] = 1.0

        X_train_scaled = (X_train - train_mean_s) / train_std_s
        X_val_scaled = (X_val_raw - train_mean_s) / train_std_s

        # 训练模型（Ridge代替LSTM/LightGBM）
        model = RidgeRegression(alpha=RIDGE_ALPHA)
        model.fit(X_train_scaled, y_train)

        # 预测验证集
        preds = model.predict(X_val_scaled)

        # 保存预测值
        valid_len = len(preds)
        all_preds[val_s:val_s + valid_len] = preds
        all_true[val_s:val_s + valid_len] = y_val_raw

    # 只保留有效样本
    valid_mask = np.isfinite(all_preds) & np.isfinite(all_true)
    preds_out = all_preds[valid_mask]
    truth_out = all_true[valid_mask]
    dates_out = dates[valid_mask]

    return dates_out, preds_out, truth_out


# ======================== 主流程 ========================
def main():
    print("=" * 70)
    print("  电力股组合回测（炜健框架 + 关键修复版）")
    print("  修复：标准化前视偏差 / 缺失值前视偏差")
    print("  框架：单股walk-forward → 截面排序 → 五分组多空")
    print("=" * 70)

    # 1. 加载因子数据
    print("\n[1/6] 加载因子数据...")
    df = pd.read_csv(os.path.join(DATA_DIR, "model_ready_10f.csv"))
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    stock_codes = sorted(df["stock_code"].unique())
    print(f"  股票数量: {len(stock_codes)}")
    print(f"  样本行数: {len(df):,}")
    print(f"  日期范围: {df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")

    # 2. 加载基准指数
    print("\n[2/6] 加载基准指数...")
    benchmarks = {}
    for name, fname in [
        ("hs300", "benchmark_hs300_000300.csv"),
        ("sw_power", "benchmark_sw_power_801161.csv"),
        ("sw_utility", "benchmark_sw_utility_801160.csv"),
    ]:
        bm = pd.read_csv(os.path.join(BM_DIR, fname))
        bm["date"] = pd.to_datetime(bm["date"])
        bm = bm.sort_values("date").reset_index(drop=True)
        bm["ret"] = bm["close"].pct_change()
        benchmarks[name] = bm.set_index("date")["ret"]
        print(f"  {name}: {len(bm)} 天")

    # 3. 对每只股票做walk-forward预测
    print(f"\n[3/6] 对{len(stock_codes)}只股票进行walk-forward预测...")
    all_predictions = {}  # {date_str: {code: pred}}
    all_actuals = {}      # {date_str: {code: actual}}

    for idx, code in enumerate(stock_codes, 1):
        if idx % 20 == 0 or idx == len(stock_codes):
            print(f"  进度: {idx}/{len(stock_codes)} - {code}")

        df_stock = df[df["stock_code"] == code].copy()
        if len(df_stock) < TRAIN_WINDOW + VAL_WINDOW:
            continue

        dates, preds, truth = predict_single_stock(code, df_stock)

        if len(dates) == 0:
            continue

        for d, p, t in zip(dates, preds, truth):
            d_str = str(d)[:10]
            # 只保留测试期数据
            if d_str < TEST_START_DATE:
                continue
            if d_str not in all_predictions:
                all_predictions[d_str] = {}
                all_actuals[d_str] = {}
            all_predictions[d_str][code] = float(p)
            all_actuals[d_str][code] = float(t)

    print(f"  预测完成，有效交易日: {len(all_predictions)}")

    # 4. 构建组合回测（按炜健逻辑：每5天调仓，五分组）
    print("\n[4/6] 构建多空组合...")
    dates = sorted(all_predictions.keys())

    group_results = []
    prev_long = set()
    prev_short = set()

    for i, date in enumerate(dates):
        if i % REBALANCE_FREQ != 0:  # 非调仓日跳过（炜健的逻辑）
            continue

        preds_t = all_predictions.get(date, {})
        actuals_t = all_actuals.get(date, {})

        if len(preds_t) < N_GROUPS * 2:
            continue

        # 按预测值排序（从小到大）
        sorted_codes = sorted(preds_t.keys(), key=lambda c: preds_t[c])
        n = len(sorted_codes)
        q_size = n // N_GROUPS

        # 五等分（按炜健：Q1做空，Q5做多）
        groups = {}
        for g in range(1, N_GROUPS + 1):
            if g < N_GROUPS:
                groups[g] = sorted_codes[(g-1)*q_size : g*q_size]
            else:
                groups[g] = sorted_codes[(g-1)*q_size:]

        # 计算每组收益
        group_rets = {}
        for g in range(1, N_GROUPS + 1):
            rets = [actuals_t.get(c, np.nan) for c in groups[g]]
            rets = [r for r in rets if np.isfinite(r)]
            group_rets[g] = np.mean(rets) if rets else np.nan

        # 多空组合（等权）
        long_codes = set(groups[N_GROUPS])
        short_codes = set(groups[1])
        long_ret = group_rets[N_GROUPS]
        short_ret = group_rets[1]
        ls_ret = (long_ret - short_ret) / 2  # 多空各半
        lo_ret = long_ret  # 纯多头

        # 等权基准
        all_rets_vals = [actuals_t.get(c, np.nan) for c in preds_t.keys()]
        all_rets_vals = [r for r in all_rets_vals if np.isfinite(r)]
        equal_ret = np.mean(all_rets_vals) if all_rets_vals else np.nan

        # 交易成本（按炜健：平均成本，每次调仓扣一次）
        cost = (COST_BUY + COST_SELL) / 2
        ls_ret_net = ls_ret - cost
        lo_ret_net = lo_ret - cost

        # 基准收益
        date_ts = pd.Timestamp(date)
        bench_rets = {}
        for bm_name, bm_series in benchmarks.items():
            # 找最近的交易日
            if date_ts in bm_series.index:
                bench_rets[bm_name] = float(bm_series.loc[date_ts])
            else:
                pos = bm_series.index.get_indexer([date_ts], method="nearest")[0]
                if pos >= 0:
                    bench_rets[bm_name] = float(bm_series.iloc[pos])
                else:
                    bench_rets[bm_name] = 0.0
            if not np.isfinite(bench_rets[bm_name]):
                bench_rets[bm_name] = 0.0

        # 计算分组命中率（precision / recall）
        # 按实际收益排序，确定实际Top20%和Bottom20%
        sorted_by_actual = sorted(actuals_t.keys(), key=lambda c: actuals_t[c], reverse=True)
        n_actual = len(sorted_by_actual)
        top_n = n_actual // N_GROUPS
        actual_top_set = set(sorted_by_actual[:top_n])
        actual_bottom_set = set(sorted_by_actual[-top_n:])

        pred_top_set = long_codes
        pred_bottom_set = short_codes

        # Top命中率：预测为Top的股票中，实际也在Top的比例
        top_hit = len(pred_top_set & actual_top_set) / len(pred_top_set) if len(pred_top_set) > 0 else 0.0
        # Bottom命中率：预测为Bottom的股票中，实际也在Bottom的比例
        bottom_hit = len(pred_bottom_set & actual_bottom_set) / len(pred_bottom_set) if len(pred_bottom_set) > 0 else 0.0
        # Top召回率：实际Top的股票中，被预测命中的比例
        top_recall = len(pred_top_set & actual_top_set) / len(actual_top_set) if len(actual_top_set) > 0 else 0.0

        prev_long = long_codes
        prev_short = short_codes

        group_results.append({
            "date": date,
            "group_rets": group_rets,
            "ls_ret": ls_ret,
            "ls_ret_net": ls_ret_net,
            "lo_ret": lo_ret,
            "lo_ret_net": lo_ret_net,
            "equal_ret": equal_ret,
            "bench_rets": bench_rets,
            "n_stocks": n,
            "cost": cost,
            "top_hit_rate": top_hit,
            "bottom_hit_rate": bottom_hit,
            "top_recall": top_recall,
        })

    print(f"  调仓次数: {len(group_results)}")

    # 5. 计算指标
    print("\n[5/6] 计算回测指标...")

    def calc_metrics(rets, dates_list, annual_days=252):
        """按炜健的方式计算指标（252/期数 年化）"""
        rets = np.asarray(rets, dtype=np.float64)
        rets = rets[np.isfinite(rets)]
        if len(rets) == 0:
            return {}

        n = len(rets)
        total_ret = np.prod(1 + rets) - 1
        # 按炜健：252 / 调仓次数 年化
        annual_ret = (1 + total_ret) ** (252 / (n * REBALANCE_FREQ)) - 1
        volatility = np.std(rets, ddof=1) * np.sqrt(252 / REBALANCE_FREQ)
        sharpe = annual_ret / volatility if volatility > 1e-12 else 0.0

        # 最大回撤
        cum = np.cumprod(1 + rets)
        peak = np.maximum.accumulate(cum)
        drawdown = (cum - peak) / peak
        max_dd = float(np.min(drawdown))
        calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

        # 索提诺
        neg_rets = rets[rets < 0]
        downside_std = np.std(neg_rets, ddof=1) * np.sqrt(252 / REBALANCE_FREQ) if len(neg_rets) > 0 else 0.0
        sortino = annual_ret / downside_std if downside_std > 1e-12 else 0.0

        # VaR
        var95 = float(np.percentile(rets, 5))
        cvar95 = float(np.mean(rets[rets <= var95])) if np.any(rets <= var95) else 0.0

        win_rate = float(np.mean(rets > 0))
        wins = rets[rets > 0]
        losses = rets[rets < 0]
        pl_ratio = float(np.mean(wins) / abs(np.mean(losses))) if len(wins) > 0 and len(losses) > 0 else 0.0

        return {
            "total_return": float(total_ret),
            "annual_return": float(annual_ret),
            "volatility": float(volatility),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_dd),
            "calmar": float(calmar),
            "sortino": float(sortino),
            "var95": var95,
            "cvar95": cvar95,
            "win_rate": win_rate,
            "profit_loss_ratio": pl_ratio,
            "n_periods": n,
        }

    ls_rets = [r["ls_ret_net"] for r in group_results]
    lo_rets = [r["lo_ret_net"] for r in group_results]
    eq_rets = [r["equal_ret"] for r in group_results]
    dates_list = [r["date"] for r in group_results]

    ls_metrics = calc_metrics(ls_rets, dates_list)
    lo_metrics = calc_metrics(lo_rets, dates_list)
    eq_metrics = calc_metrics(eq_rets, dates_list)

    # 基准指标
    bench_metrics = {}
    for bm_name in benchmarks.keys():
        bm_rets = [r["bench_rets"][bm_name] for r in group_results]
        bench_metrics[bm_name] = calc_metrics(bm_rets, dates_list)

    # Beta / Alpha
    ls_rets_arr = np.array(ls_rets)
    for bm_name in benchmarks.keys():
        bm_rets_arr = np.array([r["bench_rets"][bm_name] for r in group_results])
        mask = np.isfinite(ls_rets_arr) & np.isfinite(bm_rets_arr)
        if mask.sum() > 2:
            cov = np.cov(ls_rets_arr[mask], bm_rets_arr[mask])[0, 1]
            var_b = np.var(bm_rets_arr[mask], ddof=1)
            beta = cov / var_b if var_b > 1e-12 else 0.0
            alpha = np.mean(ls_rets_arr[mask]) - beta * np.mean(bm_rets_arr[mask])
            ls_metrics[f"beta_{bm_name}"] = float(beta)
            ls_metrics[f"alpha_{bm_name}"] = float(alpha)

    # IC指标
    all_ic = []
    all_rank_ic = []
    for date in dates_list:
        preds_t = all_predictions.get(date, {})
        actuals_t = all_actuals.get(date, {})
        if len(preds_t) > 5:
            codes = list(preds_t.keys())
            p = np.array([preds_t[c] for c in codes])
            a = np.array([actuals_t.get(c, np.nan) for c in codes])
            all_ic.append(ic(p, a))
            all_rank_ic.append(rank_ic(p, a))

    ic_metrics = {
        "ic_mean": float(np.mean(all_ic)) if all_ic else 0.0,
        "ic_std": float(np.std(all_ic)) if all_ic else 0.0,
        "icir": float(np.mean(all_ic) / np.std(all_ic)) if len(all_ic) > 1 and np.std(all_ic) > 1e-12 else 0.0,
        "ic_win_rate": float(np.mean(np.array(all_ic) > 0)) if all_ic else 0.0,
        "rank_ic_mean": float(np.mean(all_rank_ic)) if all_rank_ic else 0.0,
        "rank_ic_std": float(np.std(all_rank_ic)) if all_rank_ic else 0.0,
        "rank_icir": float(np.mean(all_rank_ic) / np.std(all_rank_ic)) if len(all_rank_ic) > 1 and np.std(all_rank_ic) > 1e-12 else 0.0,
        "n_dates": len(all_ic),
    }

    # 分组命中率指标
    hit_metrics = {
        "top_hit_rate_mean": float(np.mean([r["top_hit_rate"] for r in group_results])),
        "bottom_hit_rate_mean": float(np.mean([r["bottom_hit_rate"] for r in group_results])),
        "top_recall_mean": float(np.mean([r["top_recall"] for r in group_results])),
    }

    # 超额收益（相对各基准）
    excess_returns = {}
    for bm_name in benchmarks.keys():
        bm_rets_arr = np.array([r["bench_rets"][bm_name] for r in group_results])
        mask = np.isfinite(ls_rets_arr) & np.isfinite(bm_rets_arr)
        if mask.sum() > 0:
            excess = float(np.mean(ls_rets_arr[mask] - bm_rets_arr[mask]))
            # 年化超额收益
            excess_annual = excess * (252 / REBALANCE_FREQ)
            excess_returns[bm_name] = {
                "excess_return_per_period": excess,
                "excess_return_annual": excess_annual,
            }

    # 6. 生成图表
    print("\n[6/6] 生成图表...")

    # 图1: 净值曲线
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    # 多空策略
    nav = np.cumprod(1 + np.array(ls_rets))
    ax.plot(dates_list, nav, label="多空策略（Ridge，扣费后）", linewidth=2, color="#E63946")
    # 纯多头
    nav_lo = np.cumprod(1 + np.array(lo_rets))
    ax.plot(dates_list, nav_lo, label="纯多头（Q5，扣费后）", linewidth=1.5, color="#F4A261", alpha=0.8)
    # 等权电力股
    nav_eq = np.cumprod(1 + np.array(eq_rets))
    ax.plot(dates_list, nav_eq, label="等权电力股", linewidth=1.5, linestyle="--", color="#6c757d")
    # 基准
    for bm_name, bm_label, ls_style in [
        ("sw_power", "申万电力", "-."),
        ("sw_utility", "申万公用事业", "-."),
        ("hs300", "沪深300", ":"),
    ]:
        bm_rets = [r["bench_rets"][bm_name] for r in group_results]
        bm_nav = np.cumprod(1 + np.array(bm_rets))
        ax.plot(dates_list, bm_nav, label=bm_label, linestyle=ls_style, linewidth=1, alpha=0.6, color="gray")

    ax.set_title("炜健框架（修复版）— 净值曲线（5日调仓）", fontsize=14, fontweight="bold")
    ax.set_ylabel("净值（初始=1）")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1.0, color="black", linewidth=0.5, linestyle="--")

    # 回撤
    ax2 = axes[1]
    cum = np.cumprod(1 + np.array(ls_rets))
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    ax2.fill_between(dates_list, dd, 0, alpha=0.3, color="#E63946")
    ax2.plot(dates_list, dd, linewidth=0.8, color="#E63946")
    ax2.set_ylabel("回撤")
    ax2.set_xlabel("日期")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_nav_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 01_nav_curve.png")

    # 图2: IC时序
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    ax = axes[0]
    ic_arr = np.array(all_ic)
    colors_bar = ["#E63946" if v < 0 else "#2A9D8F" for v in ic_arr]
    ax.bar(range(len(ic_arr)), ic_arr, color=colors_bar, alpha=0.7, width=1.0)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axhline(y=np.mean(ic_arr), color="#E63946", linewidth=1.5, linestyle="--",
               label=f"IC均值={np.mean(ic_arr):.4f}")
    ax.set_title("IC 时序图（单股Ridge预测 + 截面排序）", fontsize=13, fontweight="bold")
    ax.set_ylabel("IC")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ric_arr = np.array(all_rank_ic)
    colors_bar2 = ["#E63946" if v < 0 else "#2A9D8F" for v in ric_arr]
    ax.bar(range(len(ric_arr)), ric_arr, color=colors_bar2, alpha=0.7, width=1.0)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.axhline(y=np.mean(ric_arr), color="#E63946", linewidth=1.5, linestyle="--",
               label=f"Rank IC均值={np.mean(ric_arr):.4f}")
    ax.set_title("Rank IC 时序图", fontsize=13, fontweight="bold")
    ax.set_ylabel("Rank IC")
    ax.set_xlabel("调仓日")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_ic_timeseries.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 02_ic_timeseries.png")

    # 图3: 五分组收益
    fig, ax = plt.subplots(figsize=(8, 5))
    group_avg = {}
    for g in range(1, N_GROUPS + 1):
        rets = [r["group_rets"][g] for r in group_results if np.isfinite(r["group_rets"].get(g, np.nan))]
        ann = np.mean(rets) * (252 / REBALANCE_FREQ)
        group_avg[f"Q{g}"] = ann

    bars = ax.bar(group_avg.keys(), [v * 100 for v in group_avg.values()],
                  color=["#E63946" if v < 0 else "#2A9D8F" for v in group_avg.values()],
                  alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_title("五分组年化收益（单股Ridge预测 + 截面排序）", fontsize=12, fontweight="bold")
    ax.set_ylabel("年化收益 (%)")
    ax.set_xlabel("分组（Q1最低，Q5最高）")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, group_avg.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.5 if val >= 0 else -1.5),
                f"{val*100:.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_quintile_returns.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 03_quintile_returns.png")

    # 图4: 年度收益
    fig, ax = plt.subplots(figsize=(8, 5))
    yearly = {}
    for r in group_results:
        year = r["date"][:4]
        if year not in yearly:
            yearly[year] = []
        yearly[year].append(r["ls_ret_net"])

    years = sorted(yearly.keys())
    year_rets = []
    for y in years:
        rets_arr = np.array(yearly[y])
        rets_arr = rets_arr[np.isfinite(rets_arr)]
        total = np.prod(1 + rets_arr) - 1
        year_rets.append(total * 100)

    bars = ax.bar(years, year_rets,
                  color=["#E63946" if v < 0 else "#2A9D8F" for v in year_rets],
                  alpha=0.8, edgecolor="black", linewidth=0.5)
    ax.set_title("年度收益（多空策略，扣费后）", fontsize=12, fontweight="bold")
    ax.set_ylabel("年度收益 (%)")
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    for bar, val in zip(bars, year_rets):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.5 if val >= 0 else -2),
                f"{val:.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_yearly_returns.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 04_yearly_returns.png")

    # 输出结果汇总
    print("\n" + "=" * 70)
    print("  回测结果汇总（炜健框架 + 关键修复）")
    print("=" * 70)

    print(f"\n{'指标':<15} {'多空策略':>12} {'纯多头':>12} {'等权电力股':>12}")
    print("-" * 55)

    metric_show = [
        ("累计收益(%)", "total_return", True),
        ("年化收益(%)", "annual_return", True),
        ("波动率(%)", "volatility", True),
        ("夏普比率", "sharpe", False),
        ("最大回撤(%)", "max_drawdown", True),
        ("卡玛比率", "calmar", False),
        ("索提诺比率", "sortino", False),
        ("胜率(%)", "win_rate", True),
        ("盈亏比", "profit_loss_ratio", False),
    ]

    for label, key, is_pct in metric_show:
        vals = []
        for m in [ls_metrics, lo_metrics, eq_metrics]:
            v = m.get(key, 0)
            if is_pct:
                vals.append(f"{v*100:.2f}%")
            else:
                vals.append(f"{v:.4f}")
        print(f"{label:<15} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")

    print(f"\n{'IC指标':<18} {'数值':>12}")
    print("-" * 33)
    for k, label in [
        ("ic_mean", "IC均值"),
        ("icir", "ICIR"),
        ("ic_win_rate", "IC胜率(%)"),
        ("rank_ic_mean", "Rank IC均值"),
        ("rank_icir", "Rank ICIR"),
    ]:
        v = ic_metrics[k]
        if "胜率" in label:
            print(f"{label:<18} {v*100:>11.2f}%")
        else:
            print(f"{label:<18} {v:>12.4f}")

    print(f"\n{'分组命中率':<18} {'数值':>12}")
    print("-" * 33)
    for k, label in [
        ("top_hit_rate_mean", "Top组命中率(%)"),
        ("bottom_hit_rate_mean", "Bottom组命中率(%)"),
        ("top_recall_mean", "Top组召回率(%)"),
    ]:
        v = hit_metrics[k]
        print(f"{label:<18} {v*100:>11.2f}%")

    print(f"\n{'Beta / Alpha / 超额收益':<22} {'申万电力':>12} {'申万公用事业':>14} {'沪深300':>12}")
    print("-" * 65)
    for metric_key, label in [
        ("beta", "Beta"),
        ("alpha", "Alpha(每期)"),
    ]:
        vals = []
        for bm_name in ["sw_power", "sw_utility", "hs300"]:
            v = ls_metrics.get(f"{metric_key}_{bm_name}", 0)
            vals.append(f"{v:.6f}")
        print(f"{label:<22} {vals[0]:>12} {vals[1]:>14} {vals[2]:>12}")

    for metric_key, label in [
        ("excess_return_annual", "年化超额收益(%)"),
    ]:
        vals = []
        for bm_name in ["sw_power", "sw_utility", "hs300"]:
            v = excess_returns.get(bm_name, {}).get(metric_key, 0)
            vals.append(f"{v*100:.2f}%")
        print(f"{label:<22} {vals[0]:>12} {vals[1]:>14} {vals[2]:>12}")

    print(f"\n{'五分组年化收益':<15}")
    print("-" * 30)
    for g in range(1, N_GROUPS + 1):
        rets = [r["group_rets"][g] for r in group_results if np.isfinite(r["group_rets"].get(g, np.nan))]
        ann = np.mean(rets) * (252 / REBALANCE_FREQ)
        print(f"  Q{g}: {ann*100:>10.2f}%")

    # 保存详细结果
    summary = {
        "ls_metrics": ls_metrics,
        "lo_metrics": lo_metrics,
        "eq_metrics": eq_metrics,
        "ic_metrics": ic_metrics,
        "hit_metrics": hit_metrics,
        "excess_returns": excess_returns,
        "bench_metrics": bench_metrics,
        "n_rebalance": len(group_results),
        "n_stocks": len(stock_codes),
        "fixes_applied": [
            "1. 标准化：每个fold内用训练集fit，消除前视偏差",
            "2. 缺失值：每个fold用训练集均值填充，消除前视偏差",
        ],
        "model_note": "原LSTM/LightGBM替换为Ridge回归（环境无PyTorch/LightGBM），框架逻辑保持一致",
    }

    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n结果已保存至: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
