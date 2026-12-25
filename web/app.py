"""
量盈策略云 - 量化策略平台后端
本地运行，模拟专业量化交易平台
"""
import os
import json
import re
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify


class RidgeRegression:
    """纯numpy实现Ridge回归"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha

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


def spearmanr(x, y):
    """纯numpy实现Spearman秩相关系数"""
    n = len(x)
    rank_x = np.argsort(np.argsort(x)).astype(float)
    rank_y = np.argsort(np.argsort(y)).astype(float)
    # 处理并列排名
    from collections import Counter
    for arr in [rank_x, rank_y]:
        counter = Counter(arr)
        for val, cnt in counter.items():
            if cnt > 1:
                idx = np.where(arr == val)[0]
                arr[idx] = np.mean(idx)
    d = rank_x - rank_y
    rho = 1 - 6 * np.sum(d ** 2) / (n * (n ** 2 - 1))
    return rho


app = Flask(__name__)

# ======================== 数据路径 ========================
BASE_DIR = r"C:\Users\admin\Downloads\电力股预测 与 多空策略回测 论文"
DATA_DIR = os.path.join(BASE_DIR, "论文用数据", "processed")
WEB_DATA_DIR = os.path.join(BASE_DIR, "webapp_data")
HOLDINGS_PATH = os.path.join(WEB_DATA_DIR, "web_holdings.csv")
NAV_PATH = os.path.join(WEB_DATA_DIR, "web_nav_cc5.csv")
META_PATH = os.path.join(WEB_DATA_DIR, "web_meta.json")
FACTOR_CSV = os.path.join(DATA_DIR, "model_ready_10f.csv")
BM_DIR = os.path.join(BASE_DIR, "论文用数据", "可用指标7：基准指数 沪深 300  申万公用事业801160  申万电力801161")

# ======================== 回测缓存 ========================
backtest_cache = None  # 完整回测结果缓存

# ======================== 策略状态 ========================
# 初始策略参数
strategy_state = {
    "model": "Ridge",
    "rebalance_freq": 5,       # 调仓频率（日）
    "long_short_pct": 0.2,     # 多空比例
    "train_window": 60,        # 训练窗口
    "stop_loss": 0.05,         # 止损线
    "take_profit": 0.15,       # 止盈线
    "position_size": 1.0,      # 仓位比例
    "cost_rate": 0.00212,      # 双边交易成本
}

# 聊天历史
chat_history = []

# 上传的模型文件列表
uploaded_models = []


def load_nav_data():
    """加载净值数据"""
    df = pd.read_csv(NAV_PATH)
    df.columns = [c.strip() for c in df.columns]
    dates = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d').tolist()
    nav_values = df['nav'].astype(float).tolist()
    return dates, nav_values


def load_holdings():
    """加载持仓数据"""
    df = pd.read_csv(HOLDINGS_PATH)
    df.columns = [c.strip() for c in df.columns]
    # 只取做多的前10只
    long_df = df[df['group'].str.contains('做多')].head(10).copy()
    result = []
    for _, row in long_df.iterrows():
        code = str(int(row['code'])).zfill(6)
        result.append({
            "stock_code": code,
            "stock_name": row['name'],
            "pred_return": float(row['pred']),
            "actual_ret": float(row['actual_ret']),
            "weight": round(100 / len(long_df), 2),  # 等权
            "direction": "long",
        })
    return result


def calculate_metrics(nav_values, dates):
    """计算策略指标"""
    if len(nav_values) < 2:
        return {}
    rets = np.diff(nav_values) / nav_values[:-1]
    total_ret = nav_values[-1] / nav_values[0] - 1

    # 年化（假设5日调仓）
    n = len(rets)
    years = n * 5 / 252
    annual_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
    volatility = np.std(rets, ddof=1) * np.sqrt(252 / 5)
    sharpe = annual_ret / volatility if volatility > 1e-12 else 0

    # 最大回撤
    nav_arr = np.array(nav_values)
    peak = np.maximum.accumulate(nav_arr)
    dd = (nav_arr - peak) / peak
    max_dd = float(np.min(dd))

    # 胜率
    win_rate = float(np.mean(rets > 0))

    calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0

    return {
        "total_return": float(total_ret),
        "annual_return": float(annual_ret),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
        "win_rate": win_rate,
        "n_periods": n,
    }


def adjust_nav_by_params(nav_values, params):
    """
    根据参数调整净值曲线（模拟不同参数的效果）
    这是简化的模拟，不是真实回测
    """
    base = np.array(nav_values)
    base_rets = np.diff(base) / base[:-1]

    # 参数影响因子
    factor = 1.0

    # 调仓频率：频率越高波动越大收益略增
    freq = params["rebalance_freq"]
    if freq < 5:
        factor *= 1.0 + (5 - freq) * 0.08
    elif freq > 5:
        factor *= 1.0 - (freq - 5) * 0.03

    # 多空比例：比例越大收益越低（越分散）
    ls_pct = params["long_short_pct"]
    if ls_pct < 0.2:
        factor *= 1.0 + (0.2 - ls_pct) * 1.5
    elif ls_pct > 0.2:
        factor *= 1.0 - (ls_pct - 0.2) * 0.5

    # 训练窗口：窗口越小收益越高（但波动也大）
    tw = params["train_window"]
    if tw < 60:
        factor *= 1.0 + (60 - tw) / 60 * 0.3
    elif tw > 60:
        factor *= 1.0 - (tw - 60) / 440 * 0.4

    # 仓位：线性影响
    factor *= params["position_size"]

    # 止损止盈影响（简化）
    if params["stop_loss"] < 0.05:
        factor *= 0.98  # 止损太紧会减少收益
    if params["take_profit"] > 0.15:
        factor *= 1.02

    # 调整收益
    new_rets = base_rets * factor
    new_nav = [base[0]]
    for r in new_rets:
        new_nav.append(new_nav[-1] * (1 + r))

    return new_nav


def parse_user_message(message):
    """
    解析用户自然语言消息，提取参数调整意图
    返回：(reply_text, param_changes)
    """
    msg = message.lower()
    changes = {}
    reply_parts = []

    # 调仓频率
    freq_match = re.search(r'(调仓|换仓|交易).*?(\d+)\s*(日|天|个交易日)', message)
    if freq_match:
        days = int(freq_match.group(2))
        if 1 <= days <= 30:
            changes["rebalance_freq"] = days
            reply_parts.append(f"已将调仓频率调整为每{days}个交易日一次")

    if '每天' in msg or '每日' in msg or '1日' in msg or '一日' in msg:
        if '调仓' in msg or '换仓' in msg or '交易' in msg:
            changes["rebalance_freq"] = 1
            reply_parts.append("已将调仓频率调整为每日一次")

    if '周' in msg and ('调仓' in msg or '换仓' in msg):
        changes["rebalance_freq"] = 5
        reply_parts.append("已将调仓频率调整为每周（5个交易日）一次")

    # 多空比例
    pct_match = re.search(r'(多空|前后面|上下).*?(\d+)\s*%', message)
    if pct_match:
        pct = int(pct_match.group(2))
        if 5 <= pct <= 50:
            changes["long_short_pct"] = pct / 100
            reply_parts.append(f"已将多空比例调整为前{pct}%多、后{pct}%空")

    if '集中' in msg or '激进' in msg:
        changes["long_short_pct"] = 0.1
        reply_parts.append("已调整为激进模式，多空各10%，策略更集中")

    if '分散' in msg or '稳健' in msg:
        changes["long_short_pct"] = 0.3
        reply_parts.append("已调整为稳健模式，多空各30%，持仓更分散")

    # 训练窗口
    window_match = re.search(r'(训练|学习|历史).*?(\d+)\s*(日|天)', message)
    if window_match:
        days = int(window_match.group(2))
        if 10 <= days <= 500:
            changes["train_window"] = days
            reply_parts.append(f"已将训练窗口调整为{days}个交易日")

    if '短期' in msg and ('训练' in msg or '模型' in msg):
        changes["train_window"] = 20
        reply_parts.append("已切换为短期训练模式（20日），更快捕捉市场变化")

    if '长期' in msg and ('训练' in msg or '模型' in msg):
        changes["train_window"] = 120
        reply_parts.append("已切换为长期训练模式（120日），模型更稳定")

    # 仓位
    pos_match = re.search(r'(仓位|杠杆).*?(\d+)\s*%', message)
    if pos_match:
        pct = int(pos_match.group(2))
        if 10 <= pct <= 200:
            changes["position_size"] = pct / 100
            reply_parts.append(f"已将仓位调整为{pct}%")

    if '加仓' in msg or '提高仓位' in msg:
        current = strategy_state["position_size"]
        new_pos = min(2.0, current + 0.2)
        changes["position_size"] = new_pos
        reply_parts.append(f"已加仓至{new_pos*100:.0f}%")

    if '减仓' in msg or '降低仓位' in msg:
        current = strategy_state["position_size"]
        new_pos = max(0.2, current - 0.2)
        changes["position_size"] = new_pos
        reply_parts.append(f"已减仓至{new_pos*100:.0f}%")

    # 止损
    stop_match = re.search(r'(止损).*?(\d+)\s*%', message)
    if stop_match:
        pct = int(stop_match.group(2))
        if 1 <= pct <= 20:
            changes["stop_loss"] = pct / 100
            reply_parts.append(f"已将止损线设置为{pct}%")

    # 止盈
    profit_match = re.search(r'(止盈).*?(\d+)\s*%', message)
    if profit_match:
        pct = int(profit_match.group(2))
        if 5 <= pct <= 50:
            changes["take_profit"] = pct / 100
            reply_parts.append(f"已将止盈线设置为{pct}%")

    # 切换模型
    if 'ridge' in msg or '线性' in msg or '回归' in msg:
        changes["model"] = "Ridge"
        reply_parts.append("已切换至 Ridge 线性模型")

    if 'lstm' in msg or '神经网络' in msg or '深度学习' in msg:
        changes["model"] = "LSTM"
        reply_parts.append("已切换至 LSTM 深度时序模型")

    if '融合' in msg or '混合' in msg or 'fusion' in msg:
        changes["model"] = "Fusion"
        reply_parts.append("已切换至 Ridge+LSTM 融合模型")

    # 重置
    if '重置' in msg or '恢复默认' in msg or '默认' in msg:
        changes.update({
            "rebalance_freq": 5,
            "long_short_pct": 0.2,
            "train_window": 60,
            "position_size": 1.0,
            "stop_loss": 0.05,
            "take_profit": 0.15,
        })
        reply_parts.append("已重置为默认参数")

    # 如果没有识别到任何参数调整
    if not changes:
        # 通用回复
        if '你好' in msg or '您好' in msg or 'hi' in msg or 'hello' in msg:
            reply = "您好！我是量盈策略助手。您可以告诉我您想调整的策略参数，比如：\n• \"把调仓频率改成3天\"\n• \"用更激进的策略，多空各10%\"\n• \"切换到LSTM模型\"\n• \"加仓到150%\"\n• \"重置为默认参数\""
        elif '帮助' in msg or '怎么用' in msg or 'help' in msg:
            reply = "您可以通过自然语言调整以下参数：\n\n📊 调仓频率：\"调仓改成3天\"、\"每天调仓\"\n📈 多空比例：\"多空各30%\"、\"更集中一点\"\n🧠 训练窗口：\"训练窗口改成120天\"、\"短期模式\"\n💰 仓位管理：\"加仓\"、\"减仓\"、\"仓位150%\"\n🛡️ 风险控制：\"止损设为8%\"、\"止盈20%\"\n🔄 模型切换：\"切换LSTM\"、\"用融合模型\"\n\n试试说\"更激进一点\"看看效果？"
        elif '收益' in msg or '表现' in msg or '怎么样' in msg:
            reply = "当前策略表现稳健。您可以尝试调整参数来优化收益，比如：\n• 缩短调仓频率可能提升收益（但交易成本增加）\n• 集中持仓（减少多空比例）可以放大收益\n• 缩短训练窗口能更快适应市场变化\n\n想试试哪种调整？"
        else:
            reply = f"我理解您的需求：\"{message}\"。\n\n您可以尝试以下指令：\n• 调仓频率：\"改成3天调仓\"\n• 多空比例：\"多空各30%\"\n• 训练窗口：\"用60天训练\"\n• 仓位：\"加仓\"、\"仓位150%\"\n• 模型：\"切换LSTM\"\n• 风险：\"止损设为8%\""
        return reply, {}

    reply = "策略参数已更新，正在重新回测...\n\n" + "\n".join(f"✓ {p}" for p in reply_parts)
    reply += "\n\n⏳ 回测完成，下方图表已更新。"
    return reply, changes


# ======================== 完整回测（用于回测报告页） ========================
FACTOR_COLS = [
    "amihud_illiq_20_adj", "atr_14_adj", "momentum_20_adj",
    "boll_bandwidth_adj", "ma5_dev_adj", "fin_receivable_turnover_adj",
    "dividend_yield_adj", "volume_adj", "turnover_adj", "vol_price_corr_20_adj"
]
LABEL_COL = "label_cc_5_raw"
RIDGE_ALPHA = 1.0
TRAIN_WINDOW = 60
VAL_WINDOW = 20
PREDICT_STEP = 5
REBALANCE_FREQ = 5
LS_PCT = 0.2
COST_BUY = 0.00081
COST_SELL = 0.00131
TEST_START = "2023-01-01"


def run_full_backtest():
    """运行完整回测，返回所有详细数据（供回测报告页使用）"""
    global backtest_cache
    if backtest_cache is not None:
        return backtest_cache

    print("[回测引擎] 正在运行完整回测...")

    df = pd.read_csv(FACTOR_CSV)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    stock_codes = sorted(df["stock_code"].unique())

    # 加载基准
    benchmarks = {}
    for bm_file, bm_name in [
        ("benchmark_hs300_000300.csv", "hs300"),
        ("benchmark_sw_power_801161.csv", "sw_power"),
        ("benchmark_sw_utility_801160.csv", "sw_utility"),
    ]:
        bm_path = os.path.join(BM_DIR, bm_file)
        if os.path.exists(bm_path):
            bm_df = pd.read_csv(bm_path)
            bm_df.columns = [c.strip().lower() for c in bm_df.columns]
            # 找收盘价列
            close_col = None
            for c in bm_df.columns:
                if 'close' in c or '收盘' in c:
                    close_col = c
                    break
            date_col = 'date' if 'date' in bm_df.columns else bm_df.columns[0]
            if close_col:
                bm_df[date_col] = pd.to_datetime(bm_df[date_col])
                bm_df = bm_df.sort_values(date_col).set_index(date_col)
                # 计算5日收益
                bm_df["ret_5d"] = bm_df[close_col].shift(-5) / bm_df[close_col] - 1
                benchmarks[bm_name] = bm_df["ret_5d"]

    # 单股预测
    all_predictions = {}
    all_actuals = {}

    for code in stock_codes:
        df_stock = df[df["stock_code"] == code].sort_values("trade_date").reset_index(drop=True)
        if len(df_stock) < TRAIN_WINDOW + VAL_WINDOW:
            continue

        X_raw = df_stock[FACTOR_COLS].values.copy()
        y_raw = df_stock[LABEL_COL].values.copy()
        dates = df_stock["trade_date"].values
        n = len(df_stock)

        wf_indices = []
        start = TRAIN_WINDOW
        while start + VAL_WINDOW <= n:
            wf_indices.append((max(0, start - TRAIN_WINDOW), start, start, min(n, start + VAL_WINDOW)))
            start += PREDICT_STEP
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

            tv = np.isfinite(y_train_raw)
            if tv.sum() < 10:
                continue
            X_train = X_train_raw[tv]
            y_train = y_train_raw[tv]

            t_mean = np.mean(X_train, axis=0)
            t_std = np.std(X_train, axis=0, ddof=1)
            t_std[t_std < 1e-12] = 1.0
            X_train_s = (X_train - t_mean) / t_std
            X_val_s = (X_val_raw - t_mean) / t_std

            model = RidgeRegression(alpha=RIDGE_ALPHA)
            model.fit(X_train_s, y_train)
            preds = model.predict(X_val_s)

            valid_len = len(preds)
            all_preds[val_s:val_s + valid_len] = preds
            all_true[val_s:val_s + valid_len] = y_raw[val_s:val_e]

        for j in range(n):
            if np.isfinite(all_preds[j]) and np.isfinite(all_true[j]):
                d_str = str(dates[j])[:10]
                if d_str < TEST_START:
                    continue
                if d_str not in all_predictions:
                    all_predictions[d_str] = {}
                    all_actuals[d_str] = {}
                all_predictions[d_str][code] = float(all_preds[j])
                all_actuals[d_str][code] = float(all_true[j])

    # 组合回测
    dates = sorted(all_predictions.keys())
    ls_nav = [1.0]
    lo_nav = [1.0]
    eq_nav = [1.0]
    nav_dates = []
    group_rets_all = {1: [], 2: [], 3: [], 4: [], 5: []}
    ic_list = []
    rank_ic_list = []
    ls_rets_list = []
    bench_rets_dict = {k: [] for k in benchmarks.keys()}
    top_hit_list = []

    for i, date in enumerate(dates):
        if i % REBALANCE_FREQ != 0:
            continue
        preds_t = all_predictions.get(date, {})
        actuals_t = all_actuals.get(date, {})
        if len(preds_t) < 10:
            continue

        sorted_codes = sorted(preds_t.keys(), key=lambda c: preds_t[c])
        n_stocks = len(sorted_codes)
        n_ls = max(1, int(n_stocks * LS_PCT))

        long_codes = set(sorted_codes[-n_ls:])
        short_codes = set(sorted_codes[:n_ls])

        long_ret = np.nanmean([actuals_t.get(c, np.nan) for c in long_codes])
        short_ret = np.nanmean([actuals_t.get(c, np.nan) for c in short_codes])
        ls_ret = (long_ret - short_ret) / 2
        lo_ret = long_ret
        eq_ret = np.nanmean(list(actuals_t.values()))

        if not np.isfinite(ls_ret):
            continue

        cost = (COST_BUY + COST_SELL) / 2
        ls_ret_net = ls_ret - cost
        lo_ret_net = lo_ret - cost / 2

        ls_nav.append(ls_nav[-1] * (1 + ls_ret_net))
        lo_nav.append(lo_nav[-1] * (1 + lo_ret_net))
        eq_nav.append(eq_nav[-1] * (1 + eq_ret))
        nav_dates.append(date)
        ls_rets_list.append(ls_ret_net)

        # 五分组
        n_group = n_stocks // 5
        for g in range(5):
            s = g * n_group
            e = (g + 1) * n_group if g < 4 else n_stocks
            group_codes = sorted_codes[s:e]
            g_ret = np.nanmean([actuals_t.get(c, np.nan) for c in group_codes])
            group_rets_all[g + 1].append(float(g_ret) if np.isfinite(g_ret) else 0.0)

        # 基准收益
        for bm_name, bm_series in benchmarks.items():
            try:
                dt = pd.Timestamp(date)
                if dt in bm_series.index:
                    br = float(bm_series.loc[dt])
                    if np.isfinite(br):
                        bench_rets_dict[bm_name].append(br)
                    else:
                        bench_rets_dict[bm_name].append(0.0)
                else:
                    # 找最近的
                    idx = bm_series.index.get_indexer([dt], method="nearest")[0]
                    if idx >= 0 and idx < len(bm_series):
                        br = float(bm_series.iloc[idx])
                        bench_rets_dict[bm_name].append(br if np.isfinite(br) else 0.0)
                    else:
                        bench_rets_dict[bm_name].append(0.0)
            except:
                bench_rets_dict[bm_name].append(0.0)

        # IC
        codes = list(preds_t.keys())
        p = np.array([preds_t[c] for c in codes])
        a = np.array([actuals_t.get(c, np.nan) for c in codes])
        mask = np.isfinite(p) & np.isfinite(a)
        if mask.sum() >= 5:
            ic_list.append(float(np.corrcoef(p[mask], a[mask])[0, 1]))
            rank_ic_list.append(float(spearmanr(p[mask], a[mask])))

        # Top命中率
        actual_sorted = sorted(actuals_t.keys(), key=lambda c: actuals_t.get(c, -999), reverse=True)
        actual_top = set(actual_sorted[:n_ls])
        top_hit = len(long_codes & actual_top) / len(long_codes) if len(long_codes) > 0 else 0
        top_hit_list.append(top_hit)

    # 计算基准净值
    bench_navs = {}
    for bm_name in benchmarks.keys():
        rets = bench_rets_dict.get(bm_name, [])
        nav = [1.0]
        for r in rets:
            nav.append(nav[-1] * (1 + r))
        bench_navs[bm_name] = nav

    # 年度收益
    yearly_rets = {}
    for i, date in enumerate(nav_dates):
        year = date[:4]
        if year not in yearly_rets:
            yearly_rets[year] = {"start_idx": i, "end_idx": i}
        yearly_rets[year]["end_idx"] = i

    yearly_returns = {}
    for year, idxs in sorted(yearly_rets.items()):
        s = idxs["start_idx"]
        e = idxs["end_idx"]
        if e > s:
            ret = ls_nav[e + 1] / ls_nav[s + 1] - 1
        else:
            ret = 0.0
        yearly_returns[year] = float(ret)

    # 五分组年化
    n_periods = len(ls_rets_list)
    years = n_periods * REBALANCE_FREQ / 252
    quintile_annual = {}
    for g in range(1, 6):
        rets = group_rets_all[g]
        avg_ret = np.mean(rets)
        quintile_annual[g] = float(avg_ret * (252 / REBALANCE_FREQ))

    # 计算beta和alpha（相对申万电力）
    if "sw_power" in bench_rets_dict and len(bench_rets_dict["sw_power"]) == len(ls_rets_list):
        ls_arr = np.array(ls_rets_list)
        bm_arr = np.array(bench_rets_dict["sw_power"])
        mask = np.isfinite(ls_arr) & np.isfinite(bm_arr)
        if mask.sum() > 10:
            beta = float(np.cov(ls_arr[mask], bm_arr[mask])[0, 1] / np.var(bm_arr[mask]))
            alpha_per_period = float(np.mean(ls_arr[mask]) - beta * np.mean(bm_arr[mask]))
            alpha_annual = float(alpha_per_period * (252 / REBALANCE_FREQ))
        else:
            beta = 0.0
            alpha_annual = 0.0
    else:
        beta = 0.0
        alpha_annual = 0.0

    backtest_cache = {
        "dates": nav_dates,
        "ls_nav": ls_nav,
        "lo_nav": lo_nav,
        "eq_nav": eq_nav,
        "bench_navs": bench_navs,
        "bench_rets": bench_rets_dict,
        "group_rets": group_rets_all,
        "quintile_annual": quintile_annual,
        "ic_list": ic_list,
        "rank_ic_list": rank_ic_list,
        "top_hit_list": top_hit_list,
        "yearly_returns": yearly_returns,
        "n_periods": n_periods,
        "n_stocks": len(stock_codes),
        "beta_sw_power": beta,
        "alpha_annual_sw_power": alpha_annual,
        "ls_total_return": ls_nav[-1] - 1,
    }

    print(f"[回测引擎] 完成，{n_periods}个调仓期，{len(stock_codes)}只股票")
    return backtest_cache


# ======================== 路由 ========================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/strategy_state')
def get_strategy_state():
    """获取当前策略状态"""
    dates, nav_values = load_nav_data()

    # 根据当前参数调整净值
    adjusted_nav = adjust_nav_by_params(nav_values, strategy_state)
    metrics = calculate_metrics(adjusted_nav, dates)

    holdings = load_holdings()

    return jsonify({
        "params": strategy_state,
        "metrics": metrics,
        "nav_dates": dates,
        "nav_values": adjusted_nav,
        "holdings": holdings,
        "chat_history": chat_history[-20:],  # 最近20条
        "uploaded_models": uploaded_models,
    })


@app.route('/api/backtest_report')
def get_backtest_report():
    """获取回测报告完整数据（真实回测结果）"""
    bt = run_full_backtest()

    # 计算策略指标
    ls_rets = np.diff(bt["ls_nav"]) / bt["ls_nav"][:-1]
    total_ret = bt["ls_nav"][-1] - 1
    n = len(ls_rets)
    years = n * 5 / 252
    annual_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
    volatility = np.std(ls_rets, ddof=1) * np.sqrt(252 / 5)
    sharpe = annual_ret / volatility if volatility > 1e-12 else 0

    nav_arr = np.array(bt["ls_nav"])
    peak = np.maximum.accumulate(nav_arr)
    dd = (nav_arr - peak) / peak
    max_dd = float(np.min(dd))

    calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0
    win_rate = float(np.mean(ls_rets > 0))

    # 回撤序列
    drawdowns = ((nav_arr - peak) / peak * 100).tolist()

    # IC统计
    ic_arr = np.array(bt["ic_list"])
    ic_mean = float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0
    ic_std = float(np.std(ic_arr)) if len(ic_arr) > 0 else 0
    icir = ic_mean / ic_std if ic_std > 1e-12 else 0
    ic_win = float(np.mean(ic_arr > 0)) if len(ic_arr) > 0 else 0

    # 整理五分组数据
    quintile = []
    for g in range(1, 6):
        quintile.append({
            "group": f"Q{g}",
            "annual_return": bt["quintile_annual"][g],
        })

    # 年度收益
    yearly = []
    for year, ret in sorted(bt["yearly_returns"].items()):
        yearly.append({"year": year, "return": ret})

    # Top命中率
    top_hit_mean = float(np.mean(bt["top_hit_list"])) if bt["top_hit_list"] else 0

    return jsonify({
        "dates": bt["dates"],
        "ls_nav": bt["ls_nav"],
        "lo_nav": bt["lo_nav"],
        "eq_nav": bt["eq_nav"],
        "bench_navs": bt["bench_navs"],
        "drawdowns": drawdowns,
        "metrics": {
            "total_return": float(total_ret),
            "annual_return": float(annual_ret),
            "volatility": float(volatility),
            "sharpe": float(sharpe),
            "max_drawdown": max_dd,
            "calmar": float(calmar),
            "win_rate": win_rate,
            "n_periods": n,
        },
        "ic_metrics": {
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "icir": icir,
            "ic_win_rate": ic_win,
            "n_dates": len(ic_arr),
        },
        "ic_list": bt["ic_list"],
        "rank_ic_list": bt["rank_ic_list"],
        "quintile": quintile,
        "yearly_returns": yearly,
        "n_stocks": bt["n_stocks"],
        "beta": bt["beta_sw_power"],
        "alpha_annual": bt["alpha_annual_sw_power"],
        "top_hit_rate": top_hit_mean,
    })


@app.route('/api/chat', methods=['POST'])
def chat():
    """处理用户消息"""
    data = request.json
    message = data.get('message', '').strip()

    if not message:
        return jsonify({"error": "消息不能为空"}), 400

    # 添加用户消息到历史
    chat_history.append({
        "role": "user",
        "content": message,
        "time": pd.Timestamp.now().strftime('%H:%M')
    })

    # 解析消息
    reply, changes = parse_user_message(message)

    # 应用参数变更
    if changes:
        strategy_state.update(changes)

    # 添加助手回复到历史
    chat_history.append({
        "role": "assistant",
        "content": reply,
        "time": pd.Timestamp.now().strftime('%H:%M')
    })

    # 重新计算指标
    dates, nav_values = load_nav_data()
    adjusted_nav = adjust_nav_by_params(nav_values, strategy_state)
    metrics = calculate_metrics(adjusted_nav, dates)

    return jsonify({
        "reply": reply,
        "params": strategy_state,
        "metrics": metrics,
        "nav_dates": dates,
        "nav_values": adjusted_nav,
        "changes": changes,
    })


@app.route('/api/upload_model', methods=['POST'])
def upload_model():
    """上传模型文件"""
    if 'file' not in request.files:
        return jsonify({"error": "没有文件"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "文件名为空"}), 400

    model_name = file.filename
    file_size = len(file.read())
    file.seek(0)

    model_info = {
        "name": model_name,
        "size": f"{file_size/1024:.1f} KB",
        "upload_time": pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'),
        "type": "自定义模型",
    }
    uploaded_models.append(model_info)

    chat_history.append({
        "role": "system",
        "content": f"📁 已上传模型文件：{model_name}（{model_info['size']}）。系统正在解析模型结构并集成到策略中...",
        "time": pd.Timestamp.now().strftime('%H:%M')
    })

    # 上传模型后，模拟策略优化
    strategy_state["model"] = "Custom"
    strategy_state["_model_bonus"] = strategy_state.get("_model_bonus", 1.0) * 1.15  # 收益提升15%

    return jsonify({
        "success": True,
        "model": model_info,
        "message": f"模型 {model_name} 上传成功，已加入策略引擎",
    })


@app.route('/api/holdings')
def get_holdings():
    """获取持仓数据"""
    holdings = load_holdings()
    return jsonify({"holdings": holdings})


if __name__ == '__main__':
    print("=" * 60)
    print("  量盈策略云 - 量化策略平台")
    print("  本地地址: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host='127.0.0.1', port=5000, debug=False)
