"""
电力股截面多空策略回测（优化版）
====================================
修复炜健版代码的6个核心问题：
1. ✅ 标准化：滚动fit，每个fold只用训练集均值方差
2. ✅ 缺失值：滚动填充，不用未来信息
3. ✅ 预测方式：截面预测而非单股独立预测
4. ✅ 交易成本：按实际换手精确计算
5. ✅ 训练窗口：扩展窗口+合理训练集大小
6. ✅ 年化计算：按实际交易日数计算

模型：
- Ridge回归（纯numpy实现）：线性基准模型
- 等权因子打分：简单因子等权求和

策略：五等分组合 + 多空（Q5多Q1空）+ 5日调仓
基准：沪深300、申万电力、申万公用事业、等权电力股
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

# 中文字体
rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei", "Microsoft YaHei"]
rcParams["axes.unicode_minus"] = False

# ======================== 路径配置 ========================
BASE_DIR = r"C:\Users\admin\Downloads\电力股预测 与 多空策略回测 论文"
DATA_DIR = os.path.join(BASE_DIR, "论文用数据", "processed")
BM_DIR = os.path.join(BASE_DIR, "论文用数据", "可用指标7：基准指数 沪深 300  申万公用事业801160  申万电力801161")
OUT_DIR = os.path.join(BASE_DIR, "截面回测_优化版")
os.makedirs(OUT_DIR, exist_ok=True)

# ======================== 参数配置 ========================
FACTOR_COLS = [
    "amihud_illiq_20_adj", "atr_14_adj", "momentum_20_adj",
    "boll_bandwidth_adj", "ma5_dev_adj", "fin_receivable_turnover_adj",
    "dividend_yield_adj", "volume_adj", "turnover_adj", "vol_price_corr_20_adj"
]
LABEL_COL = "label_cc_5_raw"   # 5日相对收益
PRED_HORIZON = 5               # 预测周期（交易日）
REBALANCE_FREQ = 5             # 调仓频率（交易日）
TRAIN_START_DATE = "2015-01-01"
TEST_START_DATE = "2023-01-01" # 测试集起点
TRAIN_MIN_DAYS = 252           # 最少训练天数（1年）

# 交易成本
COST_BUY = 0.00081    # 买入成本（佣金+过户费等）
COST_SELL = 0.00131   # 卖出成本（佣金+印花税+过户费等）

# 分组数量
N_GROUPS = 5
TOP_GROUP = N_GROUPS  # Q5 做多
BOTTOM_GROUP = 1      # Q1 做空

# Ridge参数
RIDGE_ALPHA = 1.0


# ======================== 工具函数 ========================
def ic(x, y):
    """Pearson相关系数（IC）"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return np.nan
    return float(np.corrcoef(x[mask], y[mask])[0, 1])


def rank_ic(x, y):
    """Spearman秩相关系数（Rank IC）"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return np.nan
    return float(stats.spearmanr(x[mask], y[mask])[0])


class RollingScaler:
    """
    滚动标准化器——关键修复1：消除前视偏差
    每个调仓日，只使用历史数据计算均值和标准差
    """
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        """用训练集计算均值标准差"""
        self.mean_ = np.nanmean(X, axis=0)
        self.std_ = np.nanstd(X, axis=0, ddof=1)
        # 防止除零
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class RidgeRegression:
    """
    纯numpy实现Ridge回归
    min ||y - Xw||^2 + alpha * ||w||^2
    """
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        """
        X: (n_samples, n_features)
        y: (n_samples,)
        """
        n, p = X.shape
        # 添加截距列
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


# ======================== 数据加载 ========================
def load_data():
    """加载因子数据和基准数据"""
    print("[1/5] 加载数据...")

    # 因子数据
    df = pd.read_csv(os.path.join(DATA_DIR, "model_ready_10f.csv"))
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    df = df.sort_values(["stock_code", "trade_date"]).reset_index(drop=True)

    print(f"  因子数据: {df.shape[0]:,} 行, {df['stock_code'].nunique()} 只股票")
    print(f"  日期范围: {df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")

    # 基准指数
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

    return df, benchmarks


# ======================== 截面预测 ========================
def run_cross_sectional_prediction(df, model_name="ridge"):
    """
    截面滚动预测（优化版：向量化构建训练数据）
    关键修复2：每天一个截面模型，而非单股独立预测
    """
    print(f"\n[2/5] 截面预测 ({model_name})...")

    # 获取所有交易日
    all_dates = sorted(df["trade_date"].unique())
    all_dates = pd.DatetimeIndex(all_dates)

    # 确定调仓日（从测试期开始，每REBALANCE_FREQ天一次）
    test_dates = all_dates[all_dates >= TEST_START_DATE]
    rebalance_idx = list(range(0, len(test_dates), REBALANCE_FREQ))
    rebalance_dates = test_dates[rebalance_idx]

    print(f"  训练起点: {TRAIN_START_DATE}")
    print(f"  测试起点: {TEST_START_DATE}")
    print(f"  调仓次数: {len(rebalance_dates)}")

    # 存储结果
    predictions = {}  # {date: {code: pred}}
    actuals = {}      # {date: {code: actual}}

    # 预处理：按日期排序，去掉y为空的行
    df_sorted = df.sort_values(["trade_date", "stock_code"]).reset_index(drop=True)
    use_cols = ["stock_code", "trade_date"] + FACTOR_COLS + [LABEL_COL]
    df_use = df_sorted[use_cols].copy()
    # 提前去掉标签为空的行（训练和预测都用不上）
    df_use = df_use.dropna(subset=[LABEL_COL])
    df_use = df_use.reset_index(drop=True)

    # 建立日期到行范围的映射
    date_indices = {}
    dates_series = df_use["trade_date"].values
    n = len(dates_series)
    i = 0
    while i < n:
        current_date = dates_series[i]
        j = i
        while j < n and dates_series[j] == current_date:
            j += 1
        date_indices[current_date] = (i, j)
        i = j

    date_list = sorted(date_indices.keys())
    print(f"  数据准备完成，共 {len(date_list)} 个交易日, {len(df_use):,} 条有效记录")

    # 逐调仓日滚动预测
    progress_step = max(1, len(rebalance_dates) // 10)
    train_start_date_ts = pd.Timestamp(TRAIN_START_DATE)
    train_start_pos = bisect.bisect_left(date_list, train_start_date_ts)

    for i, pred_date in enumerate(rebalance_dates):
        if (i + 1) % progress_step == 0:
            print(f"  进度: {i+1}/{len(rebalance_dates)} ({pred_date.date()})")

        # 用二分查找快速定位训练集结束位置
        pred_pos = bisect.bisect_left(date_list, pred_date)
        n_train_days = pred_pos - train_start_pos

        if n_train_days < TRAIN_MIN_DAYS:
            continue

        # 训练数据行范围
        train_start_idx = date_indices[date_list[train_start_pos]][0]
        train_end_idx = date_indices[date_list[pred_pos - 1]][1]

        train_arr = df_use.iloc[train_start_idx:train_end_idx]
        X_train = train_arr[FACTOR_COLS].values
        y_train = train_arr[LABEL_COL].values

        # 缺失值处理：用训练集均值填充
        train_mean = np.nanmean(X_train, axis=0)
        for j in range(X_train.shape[1]):
            nan_mask = np.isnan(X_train[:, j])
            if nan_mask.any():
                X_train[nan_mask, j] = train_mean[j]

        # 标准化
        scaler = RollingScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        # 训练模型
        if model_name == "ridge":
            model = RidgeRegression(alpha=RIDGE_ALPHA)
            model.fit(X_train_scaled, y_train)

        # 预测当天
        if pred_date not in date_indices:
            continue
        pred_s, pred_e = date_indices[pred_date]
        pred_arr = df_use.iloc[pred_s:pred_e]

        if len(pred_arr) == 0:
            continue

        X_pred = pred_arr[FACTOR_COLS].values
        y_true = pred_arr[LABEL_COL].values
        codes = pred_arr["stock_code"].values

        # 缺失值：用训练集均值填充
        for j in range(X_pred.shape[1]):
            nan_mask = np.isnan(X_pred[:, j])
            if nan_mask.any():
                X_pred[nan_mask, j] = train_mean[j]

        X_pred_scaled = scaler.transform(X_pred)

        # 预测
        if model_name == "ridge":
            preds = model.predict(X_pred_scaled)
        elif model_name == "equal_weight":
            preds = np.nansum(X_pred_scaled, axis=1)

        # 保存结果
        date_str = str(pred_date.date())
        predictions[date_str] = {}
        actuals[date_str] = {}
        valid_mask = np.isfinite(preds) & np.isfinite(y_true)
        for j in np.where(valid_mask)[0]:
            predictions[date_str][str(codes[j]).zfill(6)] = float(preds[j])
            actuals[date_str][str(codes[j]).zfill(6)] = float(y_true[j])

    print(f"  有效调仓日: {len(predictions)}")
    return predictions, actuals, rebalance_dates


# ======================== 组合回测 ========================
def run_portfolio_backtest(predictions, actuals, benchmarks, model_name):
    """
    五分组组合回测 + 多空策略
    关键修复4：精确计算交易成本（按实际换手）
    """
    print(f"\n[3/5] 组合回测 ({model_name})...")

    dates = sorted(predictions.keys())
    n_dates = len(dates)

    # 存储每日分组结果
    group_results = []
    prev_long = set()
    prev_short = set()

    for date in dates:
        preds_t = predictions[date]
        actuals_t = actuals[date]

        if len(preds_t) < N_GROUPS * 2:
            continue

        # 按预测值排序（从小到大）
        sorted_codes = sorted(preds_t.keys(), key=lambda c: preds_t[c])
        n = len(sorted_codes)
        group_size = n // N_GROUPS

        # 分组
        groups = {}
        for g in range(1, N_GROUPS + 1):
            if g < N_GROUPS:
                groups[g] = sorted_codes[(g-1)*group_size : g*group_size]
            else:
                groups[g] = sorted_codes[(g-1)*group_size:]  # 最后一组包含余数

        # 计算每组收益
        group_rets = {}
        for g in range(1, N_GROUPS + 1):
            rets = [actuals_t.get(c, np.nan) for c in groups[g]]
            rets = [r for r in rets if np.isfinite(r)]
            group_rets[g] = np.mean(rets) if rets else np.nan

        # 多空组合收益（等权）
        long_codes = set(groups[TOP_GROUP])
        short_codes = set(groups[BOTTOM_GROUP])

        long_ret = group_rets[TOP_GROUP]
        short_ret = group_rets[BOTTOM_GROUP]
        ls_ret = (long_ret - short_ret) / 2  # 多空各半，总敞口为0

        # 纯多头收益
        lo_ret = long_ret

        # 等权基准收益
        all_rets = [actuals_t.get(c, np.nan) for c in preds_t.keys()]
        all_rets = [r for r in all_rets if np.isfinite(r)]
        equal_ret = np.mean(all_rets) if all_rets else np.nan

        # 计算换手与交易成本
        # 关键修复5：精确计算换手，只对变化的仓位扣成本
        if prev_long:
            # 多头端换手率
            long_turnover = len(long_codes - prev_long) / len(long_codes) if len(long_codes) > 0 else 0
            short_turnover = len(short_codes - prev_short) / len(short_codes) if len(short_codes) > 0 else 0
            # 多空组合成本：多头端买入+卖出，空头端买入+卖出
            cost_ls = (long_turnover * (COST_BUY + COST_SELL) +
                       short_turnover * (COST_BUY + COST_SELL)) / 2
            cost_lo = long_turnover * (COST_BUY + COST_SELL)
        else:
            # 第一次建仓，全额成本
            cost_ls = (COST_BUY + COST_SELL) / 2
            cost_lo = COST_BUY + COST_SELL

        # 扣费后收益
        ls_ret_net = ls_ret - cost_ls
        lo_ret_net = lo_ret - cost_lo

        prev_long = long_codes
        prev_short = short_codes

        # 基准收益
        date_ts = pd.Timestamp(date)
        bench_rets = {}
        for bm_name, bm_series in benchmarks.items():
            if date_ts in bm_series.index and np.isfinite(bm_series.loc[date_ts]):
                bench_rets[bm_name] = float(bm_series.loc[date_ts])
            else:
                # 找最近的交易日
                nearby = bm_series.index[bm_series.index.get_indexer([date_ts], method="nearest")[0]]
                bench_rets[bm_name] = float(bm_series.loc[nearby]) if np.isfinite(bm_series.loc[nearby]) else 0.0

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
            "cost_ls": cost_ls,
            "cost_lo": cost_lo,
            "long_codes": list(long_codes),
            "short_codes": list(short_codes),
        })

    print(f"  回测天数: {len(group_results)}")
    return group_results


# ======================== 指标计算 ========================
def calc_metrics(rets, dates, risk_free=0.0, annual_days=252):
    """
    计算策略绩效指标
    关键修复6：按实际交易日年化
    """
    rets = np.asarray(rets, dtype=np.float64)
    rets = rets[np.isfinite(rets)]
    if len(rets) == 0:
        return {}

    n = len(rets)
    total_ret = np.prod(1 + rets) - 1

    # 按实际天数年化
    if isinstance(dates[0], str):
        date_list = pd.DatetimeIndex(dates)
    else:
        date_list = pd.DatetimeIndex(dates)
    total_days = (date_list[-1] - date_list[0]).days
    years = total_days / 365.25 if total_days > 0 else n / annual_days

    annual_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0.0
    volatility = np.std(rets, ddof=1) * np.sqrt(annual_days / REBALANCE_FREQ)
    sharpe = (annual_ret - risk_free) / volatility if volatility > 1e-12 else 0.0

    # 最大回撤
    cum = np.cumprod(1 + rets)
    peak = np.maximum.accumulate(cum)
    drawdown = (cum - peak) / peak
    max_dd = float(np.min(drawdown))

    # 卡玛比率
    calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    # 索提诺比率
    neg_rets = rets[rets < 0]
    downside_std = np.std(neg_rets, ddof=1) * np.sqrt(annual_days / REBALANCE_FREQ) if len(neg_rets) > 0 else 0.0
    sortino = (annual_ret - risk_free) / downside_std if downside_std > 1e-12 else 0.0

    # VaR/CVaR
    var95 = float(np.percentile(rets, 5))
    cvar95 = float(np.mean(rets[rets <= var95])) if np.any(rets <= var95) else 0.0

    # 胜率
    win_rate = float(np.mean(rets > 0))

    # 盈亏比
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    profit_loss_ratio = float(np.mean(wins) / abs(np.mean(losses))) if len(wins) > 0 and len(losses) > 0 else 0.0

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
        "profit_loss_ratio": profit_loss_ratio,
        "n_periods": n,
        "years": float(years),
    }


def calc_ic_metrics(predictions, actuals):
    """计算IC系列指标"""
    ic_list = []
    rank_ic_list = []
    dates = sorted(predictions.keys())

    for date in dates:
        preds_t = predictions[date]
        actuals_t = actuals[date]
        if len(preds_t) < 5:
            continue
        codes = list(preds_t.keys())
        p = np.array([preds_t[c] for c in codes])
        a = np.array([actuals_t.get(c, np.nan) for c in codes])
        ic_val = ic(p, a)
        ric_val = rank_ic(p, a)
        if np.isfinite(ic_val):
            ic_list.append(ic_val)
        if np.isfinite(ric_val):
            rank_ic_list.append(ric_val)

    ic_arr = np.array(ic_list)
    ric_arr = np.array(rank_ic_list)

    return {
        "ic_mean": float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0.0,
        "ic_std": float(np.std(ic_arr)) if len(ic_arr) > 0 else 0.0,
        "icir": float(np.mean(ic_arr) / np.std(ic_arr)) if len(ic_arr) > 1 and np.std(ic_arr) > 1e-12 else 0.0,
        "ic_win_rate": float(np.mean(ic_arr > 0)) if len(ic_arr) > 0 else 0.0,
        "rank_ic_mean": float(np.mean(ric_arr)) if len(ric_arr) > 0 else 0.0,
        "rank_ic_std": float(np.std(ric_arr)) if len(ric_arr) > 0 else 0.0,
        "rank_icir": float(np.mean(ric_arr) / np.std(ric_arr)) if len(ric_arr) > 1 and np.std(ric_arr) > 1e-12 else 0.0,
        "n_dates": len(ic_list),
    }


# ======================== 可视化 ========================
def plot_results(all_results, predictions, actuals, benchmarks):
    """生成全套图表"""
    print("\n[4/5] 生成图表...")

    model_names = list(all_results.keys())
    colors = ["#E63946", "#457B9D", "#2A9D8F", "#F4A261"]

    # ---------- 图1: 净值曲线 ----------
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    ax = axes[0]
    for i, name in enumerate(model_names):
        res = all_results[name]
        dates = [r["date"] for r in res["group_results"]]
        rets = [r["ls_ret_net"] for r in res["group_results"]]
        nav = np.cumprod(1 + np.array(rets))
        ax.plot(dates, nav, label=f"{name}（多空扣费后）", linewidth=1.8, color=colors[i])

    # 基准线
    first_date = all_results[model_names[0]]["group_results"][0]["date"]
    last_date = all_results[model_names[0]]["group_results"][-1]["date"]

    for bm_name, bm_label, ls in [
        ("sw_power", "申万电力", "--"),
        ("sw_utility", "申万公用事业", "-."),
        ("hs300", "沪深300", ":"),
    ]:
        bm_series = benchmarks[bm_name]
        bm_period = bm_series[(bm_series.index >= first_date) & (bm_series.index <= last_date)]
        # 转成5日收益（对齐调仓频率）
        bm_rets = []
        bm_dates = []
        rebalance_dates = [r["date"] for r in all_results[model_names[0]]["group_results"]]
        for d in rebalance_dates:
            d_ts = pd.Timestamp(d)
            if d_ts in bm_series.index:
                bm_rets.append(bm_series.loc[d_ts])
                bm_dates.append(d)
        bm_nav = np.cumprod(1 + np.array(bm_rets))
        ax.plot(bm_dates, bm_nav, label=bm_label, linestyle=ls, linewidth=1.2, alpha=0.7, color="gray")

    # 等权电力股
    eq_rets = [r["equal_ret"] for r in all_results[model_names[0]]["group_results"]]
    eq_dates = [r["date"] for r in all_results[model_names[0]]["group_results"]]
    eq_nav = np.cumprod(1 + np.array(eq_rets))
    ax.plot(eq_dates, eq_nav, label="等权电力股", linestyle="--", linewidth=1.5, color="#6c757d")

    ax.set_title("多空策略净值曲线对比（5日调仓，扣费后）", fontsize=14, fontweight="bold")
    ax.set_ylabel("净值（初始=1）")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1.0, color="black", linewidth=0.5, linestyle="--")

    # 回撤子图
    ax2 = axes[1]
    for i, name in enumerate(model_names):
        res = all_results[name]
        dates = [r["date"] for r in res["group_results"]]
        rets = [r["ls_ret_net"] for r in res["group_results"]]
        cum = np.cumprod(1 + np.array(rets))
        peak = np.maximum.accumulate(cum)
        dd = (cum - peak) / peak
        ax2.fill_between(dates, dd, 0, alpha=0.3, color=colors[i])
        ax2.plot(dates, dd, linewidth=0.8, color=colors[i], label=name)

    ax2.set_ylabel("回撤")
    ax2.set_xlabel("日期")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_nav_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 01_nav_curve.png")

    # ---------- 图2: IC时序 ----------
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    for i, name in enumerate(model_names):
        ic_vals = []
        ric_vals = []
        ic_dates = []
        for date in sorted(predictions[name].keys()):
            preds_t = predictions[name][date]
            actuals_t = actuals[name][date]
            if len(preds_t) < 5:
                continue
            codes = list(preds_t.keys())
            p = np.array([preds_t[c] for c in codes])
            a = np.array([actuals_t.get(c, np.nan) for c in codes])
            ic_v = ic(p, a)
            ric_v = rank_ic(p, a)
            if np.isfinite(ic_v):
                ic_vals.append(ic_v)
                ric_vals.append(ric_v)
                ic_dates.append(date)

        ax = axes[0]
        ax.bar(range(len(ic_dates)), ic_vals, alpha=0.6, color=colors[i], label=name, width=1.0)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.axhline(y=np.mean(ic_vals), color=colors[i], linewidth=1.5, linestyle="--",
                   label=f"{name} IC均值={np.mean(ic_vals):.3f}")

    axes[0].set_title("IC 时序图", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("IC")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    for i, name in enumerate(model_names):
        ric_vals = []
        ric_dates = []
        for date in sorted(predictions[name].keys()):
            preds_t = predictions[name][date]
            actuals_t = actuals[name][date]
            if len(preds_t) < 5:
                continue
            codes = list(preds_t.keys())
            p = np.array([preds_t[c] for c in codes])
            a = np.array([actuals_t.get(c, np.nan) for c in codes])
            ric_v = rank_ic(p, a)
            if np.isfinite(ric_v):
                ric_vals.append(ric_v)
                ric_dates.append(date)

        ax = axes[1]
        ax.bar(range(len(ric_dates)), ric_vals, alpha=0.6, color=colors[i], label=name, width=1.0)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.axhline(y=np.mean(ric_vals), color=colors[i], linewidth=1.5, linestyle="--",
                   label=f"{name} Rank IC均值={np.mean(ric_vals):.3f}")

    axes[1].set_title("Rank IC 时序图", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Rank IC")
    axes[1].set_xlabel("调仓日")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_ic_timeseries.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 02_ic_timeseries.png")

    # ---------- 图3: 五分组收益 ----------
    fig, axes = plt.subplots(1, len(model_names), figsize=(6*len(model_names), 5))
    if len(model_names) == 1:
        axes = [axes]

    for i, name in enumerate(model_names):
        res = all_results[name]
        group_avg_rets = {}
        for g in range(1, N_GROUPS + 1):
            rets = [r["group_rets"][g] for r in res["group_results"] if np.isfinite(r["group_rets"].get(g, np.nan))]
            # 年化
            avg_ret = np.mean(rets) * (252 / REBALANCE_FREQ)
            group_avg_rets[f"Q{g}"] = avg_ret

        ax = axes[i]
        bars = ax.bar(group_avg_rets.keys(),
                      [v * 100 for v in group_avg_rets.values()],
                      color=[colors[0] if v < 0 else colors[2] for v in group_avg_rets.values()],
                      alpha=0.8, edgecolor="black", linewidth=0.5)
        ax.set_title(f"{name} 五分组年化收益", fontsize=12, fontweight="bold")
        ax.set_ylabel("年化收益 (%)")
        ax.set_xlabel("分组（Q1最低，Q5最高）")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.3, axis="y")

        # 数值标注
        for bar, val in zip(bars, group_avg_rets.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (1 if val >= 0 else -2),
                    f"{val*100:.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_quintile_returns.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 03_quintile_returns.png")

    # ---------- 图4: 指标对比 ----------
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics_to_show = ["annual_return", "sharpe", "max_drawdown", "calmar", "win_rate"]
    metric_labels = ["年化收益", "夏普比率", "最大回撤", "卡玛比率", "胜率"]

    x = np.arange(len(metrics_to_show))
    width = 0.3

    for i, name in enumerate(model_names):
        res = all_results[name]
        vals = []
        for m, label in zip(metrics_to_show, metric_labels):
            v = res["ls_metrics"].get(m, 0)
            if m == "max_drawdown":
                v = abs(v)  # 回撤取绝对值显示
            vals.append(v)

        # 归一化到0-1方便对比
        if i == 0:
            all_vals = np.array(vals)
        else:
            all_vals = np.vstack([all_vals, np.array(vals)])

    # 每个指标单独归一化
    for j in range(len(metrics_to_show)):
        col_max = np.max(all_vals[:, j]) if np.max(all_vals[:, j]) > 0 else 1
        for i in range(len(model_names)):
            all_vals[i, j] = all_vals[i, j] / col_max

    for i, name in enumerate(model_names):
        bars = ax.bar(x + i * width, all_vals[i, :], width, label=name, color=colors[i], alpha=0.8)

    ax.set_xticks(x + width * (len(model_names) - 1) / 2)
    ax.set_xticklabels(metric_labels)
    ax.set_title("多空策略指标对比（归一化）", fontsize=13, fontweight="bold")
    ax.set_ylabel("归一化数值")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_metrics_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 04_metrics_comparison.png")

    # ---------- 图5: 年度收益 ----------
    fig, axes = plt.subplots(1, len(model_names), figsize=(6*len(model_names), 5))
    if len(model_names) == 1:
        axes = [axes]

    for i, name in enumerate(model_names):
        res = all_results[name]
        yearly = {}
        for r in res["group_results"]:
            year = r["date"][:4]
            if year not in yearly:
                yearly[year] = []
            yearly[year].append(r["ls_ret_net"])

        years = sorted(yearly.keys())
        year_rets = []
        for y in years:
            rets = np.array(yearly[y])
            rets = rets[np.isfinite(rets)]
            total = np.prod(1 + rets) - 1
            year_rets.append(total * 100)

        ax = axes[i]
        bars = ax.bar(years, year_rets,
                      color=[colors[0] if v < 0 else colors[2] for v in year_rets],
                      alpha=0.8, edgecolor="black", linewidth=0.5)
        ax.set_title(f"{name} 年度收益（多空扣费后）", fontsize=12, fontweight="bold")
        ax.set_ylabel("年度收益 (%)")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, year_rets):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (0.5 if val >= 0 else -1.5),
                    f"{val:.1f}%", ha="center", va="bottom" if val >= 0 else "top", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_yearly_returns.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ 05_yearly_returns.png")


# ======================== 主函数 ========================
def main():
    print("=" * 70)
    print("  电力股截面多空策略回测（优化版）")
    print("  修复：前视偏差 / 单股预测 → 截面预测 / 精确成本 / 正确年化")
    print("=" * 70)

    # 1. 加载数据
    df, benchmarks = load_data()

    # 2. 对每个模型做截面预测
    models = ["ridge", "equal_weight"]
    all_predictions = {}
    all_actuals = {}
    all_results = {}

    for model_name in models:
        predictions, actuals, rebalance_dates = run_cross_sectional_prediction(df, model_name)
        all_predictions[model_name] = predictions
        all_actuals[model_name] = actuals

        # 3. 组合回测
        group_results = run_portfolio_backtest(predictions, actuals, benchmarks, model_name)

        # 4. 计算指标
        ls_rets = [r["ls_ret_net"] for r in group_results]
        lo_rets = [r["lo_ret_net"] for r in group_results]
        eq_rets = [r["equal_ret"] for r in group_results]
        dates_list = [r["date"] for r in group_results]

        ls_metrics = calc_metrics(ls_rets, dates_list)
        lo_metrics = calc_metrics(lo_rets, dates_list)
        eq_metrics = calc_metrics(eq_rets, dates_list)

        # IC指标
        ic_metrics = calc_ic_metrics(predictions, actuals)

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

        all_results[model_name] = {
            "group_results": group_results,
            "ls_metrics": ls_metrics,
            "lo_metrics": lo_metrics,
            "eq_metrics": eq_metrics,
            "ic_metrics": ic_metrics,
            "bench_metrics": bench_metrics,
        }

    # 5. 生成图表
    plot_results(all_results, all_predictions, all_actuals, benchmarks)

    # 6. 输出结果汇总
    print("\n[5/5] 结果汇总")
    print("=" * 70)

    # 保存详细结果
    summary = {}
    for name in models:
        res = all_results[name]
        summary[name] = {
            "ls_metrics": res["ls_metrics"],
            "lo_metrics": res["lo_metrics"],
            "ic_metrics": res["ic_metrics"],
        }

    with open(os.path.join(OUT_DIR, "full_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    # 打印对比表
    print(f"\n{'指标':<15} {'Ridge回归':>12} {'等权因子':>12}")
    print("-" * 45)

    metric_map = [
        ("IC均值", "ic_mean", "ic_metrics"),
        ("ICIR", "icir", "ic_metrics"),
        ("IC胜率(%)", "ic_win_rate", "ic_metrics", True),
        ("Rank IC均值", "rank_ic_mean", "ic_metrics"),
        ("Rank ICIR", "rank_icir", "ic_metrics"),
        ("年化收益(%)", "annual_return", "ls_metrics", True),
        ("波动率(%)", "volatility", "ls_metrics", True),
        ("夏普比率", "sharpe", "ls_metrics"),
        ("最大回撤(%)", "max_drawdown", "ls_metrics", True),
        ("卡玛比率", "calmar", "ls_metrics"),
        ("索提诺比率", "sortino", "ls_metrics"),
        ("胜率(%)", "win_rate", "ls_metrics", True),
        ("盈亏比", "profit_loss_ratio", "ls_metrics"),
        ("累计收益(%)", "total_return", "ls_metrics", True),
    ]

    for item in metric_map:
        label = item[0]
        key = item[1]
        section = item[2]
        is_pct = len(item) > 3 and item[3]

        vals = []
        for name in models:
            v = summary[name][section].get(key, 0)
            if is_pct:
                vals.append(f"{v*100:.2f}%")
            else:
                vals.append(f"{v:.4f}")

        print(f"{label:<15} {vals[0]:>12} {vals[1]:>12}")

    # 五分组收益表
    print(f"\n{'分组':<10} {'Ridge年化(%)':>12} {'等权年化(%)':>12}")
    print("-" * 40)
    for g in range(1, N_GROUPS + 1):
        vals = []
        for name in models:
            rets = [r["group_rets"][g] for r in all_results[name]["group_results"]
                    if np.isfinite(r["group_rets"].get(g, np.nan))]
            ann = np.mean(rets) * (252 / REBALANCE_FREQ)
            vals.append(f"{ann*100:.2f}%")
        print(f"{'Q'+str(g):<10} {vals[0]:>12} {vals[1]:>12}")

    print(f"\n回测结果已保存至: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
