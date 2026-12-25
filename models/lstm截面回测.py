"""
LSTM 截面多空策略回测（截面训练版）
每个调仓日训练一次LSTM，用所有股票的数据
和XGBoost/Ridge保持一致的截面预测框架
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import json
import time
from scipy.stats import spearmanr

torch.manual_seed(42)
np.random.seed(42)

BASE_DIR = r"C:\Users\admin\Downloads\电力股预测 与 多空策略回测 论文"
DATA_DIR = os.path.join(BASE_DIR, "论文用数据", "processed")
FACTOR_CSV = os.path.join(DATA_DIR, "model_ready_10f.csv")
BM_DIR = os.path.join(BASE_DIR, "论文用数据", "可用指标7：基准指数 沪深 300  申万公用事业801160  申万电力801161")
OUTPUT_DIR = os.path.join(BASE_DIR, "webapp_data")

FACTOR_COLS = [
    "amihud_illiq_20_adj", "atr_14_adj", "momentum_20_adj",
    "boll_bandwidth_adj", "ma5_dev_adj", "fin_receivable_turnover_adj",
    "dividend_yield_adj", "volume_adj", "turnover_adj", "vol_price_corr_20_adj"
]
LABEL_COL = "label_cc_5_raw"

TRAIN_WINDOW = 60
REBALANCE_FREQ = 5
LS_PCT = 0.2
COST_BUY = 0.00081
COST_SELL = 0.00131
TEST_START = "2023-01-01"

# LSTM参数
LSTM_HIDDEN = 32
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 50
LSTM_LR = 0.002
LSTM_BATCH_SIZE = 64
SEQ_LEN = 5  # 输入序列长度（时间维度）

device = torch.device("cpu")


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_out = out[:, -1, :]
        return self.fc(last_out).squeeze(-1)


def make_sequences_by_stock(df_stock, seq_len):
    """将单只股票的数据转换为LSTM序列格式"""
    n = len(df_stock)
    if n < seq_len:
        return None, None
    X_seq = []
    y_seq = []
    for i in range(seq_len - 1, n):
        X_seq.append(df_stock[i - seq_len + 1:i + 1])
        y_seq.append(df_stock[i])
    return np.array(X_seq), np.array(y_seq)


def build_sequences(pivot_df, seq_len):
    """
    构建截面LSTM训练数据
    pivot_df: MultiIndex DataFrame, index=(date, stock_code), columns=features + label
    返回: X_seq (N, seq_len, n_features), y_seq (N,)
    """
    # 先按股票分组构建序列
    all_X = []
    all_y = []

    stock_codes = sorted(pivot_df.index.get_level_values('stock_code').unique())
    dates = sorted(pivot_df.index.get_level_values('trade_date').unique())

    for code in stock_codes:
        try:
            stock_data = pivot_df.xs(code, level='stock_code').sort_index()
        except KeyError:
            continue

        if len(stock_data) < seq_len:
            continue

        X_vals = stock_data[FACTOR_COLS].values
        y_vals = stock_data[LABEL_COL].values

        for i in range(seq_len - 1, len(stock_data)):
            seq_X = X_vals[i - seq_len + 1:i + 1]
            seq_y = y_vals[i]
            if np.isfinite(seq_y) and np.all(np.isfinite(seq_X)):
                all_X.append(seq_X)
                all_y.append(seq_y)

    if len(all_X) == 0:
        return None, None

    return np.array(all_X), np.array(all_y)


def train_lstm(model, X_train, y_train, epochs, lr, batch_size):
    """训练LSTM模型"""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    n = len(X_train)
    indices = np.arange(n)

    for epoch in range(epochs):
        np.random.shuffle(indices)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_idx = indices[start:end]

            x_batch = torch.tensor(X_train[batch_idx], dtype=torch.float32, device=device)
            y_batch = torch.tensor(y_train[batch_idx], dtype=torch.float32, device=device)

            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return model


def predict_lstm(model, X_val):
    """用LSTM预测"""
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)
        pred = model(x_tensor)
    return pred.cpu().numpy()


def run_backtest():
    print("=" * 60)
    print("LSTM 截面多空策略回测（截面训练版）")
    print("=" * 60)

    t0 = time.time()

    print("\n[1/5] 加载数据...")
    df = pd.read_csv(FACTOR_CSV)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    stock_codes = sorted(df["stock_code"].unique())
    print(f"  股票数量: {len(stock_codes)}")
    print(f"  因子数量: {len(FACTOR_COLS)}")
    print(f"  数据行数: {len(df)}")

    all_dates = sorted(df["trade_date"].dt.strftime("%Y-%m-%d").unique())
    test_dates = [d for d in all_dates if d >= TEST_START]
    print(f"  测试期日期数: {len(test_dates)}")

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
            close_col = None
            for c in bm_df.columns:
                if 'close' in c or '收盘' in c:
                    close_col = c
                    break
            date_col = 'date' if 'date' in bm_df.columns else bm_df.columns[0]
            if close_col:
                bm_df[date_col] = pd.to_datetime(bm_df[date_col])
                bm_df = bm_df.sort_values(date_col).set_index(date_col)
                bm_df["ret_5d"] = bm_df[close_col].shift(-5) / bm_df[close_col] - 1
                benchmarks[bm_name] = bm_df["ret_5d"]
    print(f"  基准指数: {list(benchmarks.keys())}")

    # 设置MultiIndex便于切片
    df_idx = df.set_index(["trade_date", "stock_code"]).sort_index()

    # 全局缺失值填充（每只股票单独前向填充+均值填充）
    print("\n  预处理缺失值...")
    df_filled = df_idx.copy()
    for code in stock_codes:
        try:
            stock_data = df_filled.xs(code, level='stock_code')
            # 前向填充
            stock_data = stock_data.ffill()
            # 剩余NaN用列均值填充
            col_mean = stock_data[FACTOR_COLS].mean()
            for col in FACTOR_COLS:
                stock_data[col] = stock_data[col].fillna(col_mean[col])
            # 写回
            for col in FACTOR_COLS + [LABEL_COL]:
                df_filled.loc[(slice(None), code), col] = stock_data[col].values
        except KeyError:
            pass

    print(f"[2/5] 截面LSTM训练（每{REBALANCE_FREQ}日调仓，序列长度={SEQ_LEN}）...")

    all_predictions = {}
    all_actuals = {}
    done = 0
    n_rebalance = len(test_dates) // REBALANCE_FREQ

    for i, date in enumerate(test_dates):
        if i % REBALANCE_FREQ != 0:
            continue

        date_ts = pd.Timestamp(date)
        train_start = date_ts - pd.Timedelta(days=TRAIN_WINDOW + SEQ_LEN)  # 多取SEQ_LEN天做序列前缀

        # 训练集窗口
        train_mask = (df_filled.index.get_level_values('trade_date') >= train_start) & \
                     (df_filled.index.get_level_values('trade_date') < date_ts)
        train_df = df_filled[train_mask].copy()

        # 预测日
        pred_df = df_filled[df_filled.index.get_level_values('trade_date') == date_ts].copy()

        if len(train_df) < 100 or len(pred_df) < 10:
            done += 1
            continue

        # 构建训练序列
        X_train_seq, y_train_seq = build_sequences(train_df, SEQ_LEN)
        if X_train_seq is None or len(X_train_seq) < 50:
            done += 1
            continue

        # 标准化（按特征维度）
        t_mean = np.mean(X_train_seq.reshape(-1, X_train_seq.shape[-1]), axis=0)
        t_std = np.std(X_train_seq.reshape(-1, X_train_seq.shape[-1]), axis=0, ddof=1)
        t_std[t_std < 1e-12] = 1.0
        X_train_s = (X_train_seq - t_mean) / t_std

        # 构建预测序列（用该日之前的SEQ_LEN-1天 + 该日）
        pred_codes = pred_df.index.get_level_values('stock_code').tolist()
        y_actual = pred_df[LABEL_COL].values

        X_pred_list = []
        valid_codes = []
        valid_actuals = []

        for j, code in enumerate(pred_codes):
            # 获取该股票在预测日前SEQ_LEN-1天到预测日的数据
            pred_start = date_ts - pd.Timedelta(days=SEQ_LEN * 3)  # 往前多找几天
            try:
                stock_history = df_filled.xs(code, level='stock_code')
                stock_history = stock_history[stock_history.index <= date_ts]
                stock_history = stock_history.tail(SEQ_LEN)

                if len(stock_history) < SEQ_LEN:
                    continue

                seq_X = stock_history[FACTOR_COLS].values
                seq_y = y_actual[j]

                if not (np.isfinite(seq_y) and np.all(np.isfinite(seq_X))):
                    continue

                X_pred_list.append(seq_X)
                valid_codes.append(code)
                valid_actuals.append(seq_y)
            except KeyError:
                continue

        if len(X_pred_list) < 10:
            done += 1
            continue

        X_pred_seq = np.array(X_pred_list)
        X_pred_s = (X_pred_seq - t_mean) / t_std

        # 训练LSTM
        model = LSTMModel(
            input_dim=len(FACTOR_COLS),
            hidden_dim=LSTM_HIDDEN,
            num_layers=LSTM_LAYERS,
            dropout=LSTM_DROPOUT,
        ).to(device)

        model = train_lstm(
            model, X_train_s, y_train_seq,
            epochs=LSTM_EPOCHS, lr=LSTM_LR, batch_size=LSTM_BATCH_SIZE
        )

        # 预测
        preds = predict_lstm(model, X_pred_s)

        # 保存结果
        all_predictions[date] = {}
        all_actuals[date] = {}
        for j, code in enumerate(valid_codes):
            if np.isfinite(preds[j]):
                all_predictions[date][code] = float(preds[j])
                all_actuals[date][code] = float(valid_actuals[j])

        done += 1
        if done % 10 == 0:
            elapsed = time.time() - t0
            print(f"  进度: {done}/{n_rebalance} ({done/n_rebalance*100:.0f}%)  已用{elapsed:.0f}s")

    print(f"  完成: {done}个调仓日")

    # 组合回测
    print("\n[3/5] 组合构建与回测...")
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

    for date in dates:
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
                    bench_rets_dict[bm_name].append(br if np.isfinite(br) else 0.0)
                else:
                    idx = bm_series.index.get_indexer([dt], method="nearest")[0]
                    if 0 <= idx < len(bm_series):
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
            rank_ic_list.append(float(spearmanr(p[mask], a[mask]).correlation))

        # Top命中率
        actual_sorted = sorted(actuals_t.keys(), key=lambda c: actuals_t.get(c, -999), reverse=True)
        actual_top = set(actual_sorted[:n_ls])
        top_hit = len(long_codes & actual_top) / len(long_codes) if len(long_codes) > 0 else 0
        top_hit_list.append(top_hit)

    # 基准净值
    bench_navs = {}
    for bm_name in benchmarks.keys():
        rets = bench_rets_dict.get(bm_name, [])
        nav = [1.0]
        for r in rets:
            nav.append(nav[-1] * (1 + r))
        bench_navs[bm_name] = nav

    # 计算指标
    ls_rets = np.array(ls_rets_list)
    total_ret = ls_nav[-1] - 1
    n_periods = len(ls_rets)
    years = n_periods * REBALANCE_FREQ / 252
    annual_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
    volatility = np.std(ls_rets, ddof=1) * np.sqrt(252 / REBALANCE_FREQ)
    sharpe = annual_ret / volatility if volatility > 1e-12 else 0

    nav_arr = np.array(ls_nav)
    peak = np.maximum.accumulate(nav_arr)
    dd = (nav_arr - peak) / peak
    max_dd = float(np.min(dd))
    calmar = annual_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0
    win_rate = float(np.mean(ls_rets > 0))

    downside_rets = ls_rets[ls_rets < 0]
    downside_std = np.std(downside_rets, ddof=1) * np.sqrt(252 / REBALANCE_FREQ) if len(downside_rets) > 1 else volatility
    sortino = annual_ret / downside_std if downside_std > 1e-12 else 0

    var95 = float(np.percentile(ls_rets, 5))
    cvar95 = float(np.mean(ls_rets[ls_rets <= var95])) if np.sum(ls_rets <= var95) > 0 else var95

    ic_arr = np.array(ic_list)
    ic_mean = float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0
    ic_std = float(np.std(ic_arr)) if len(ic_arr) > 0 else 0
    icir = ic_mean / ic_std if ic_std > 1e-12 else 0
    ic_win = float(np.mean(ic_arr > 0)) if len(ic_arr) > 0 else 0

    rank_ic_arr = np.array(rank_ic_list)
    rank_ic_mean = float(np.mean(rank_ic_arr)) if len(rank_ic_arr) > 0 else 0
    rank_ic_std = float(np.std(rank_ic_arr)) if len(rank_ic_arr) > 0 else 0
    rank_icir = rank_ic_mean / rank_ic_std if rank_ic_std > 1e-12 else 0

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
    quintile_annual = {}
    for g in range(1, 6):
        rets = group_rets_all[g]
        avg_ret = np.mean(rets)
        quintile_annual[g] = float(avg_ret * (252 / REBALANCE_FREQ))

    # Beta / Alpha
    beta = 0.0
    alpha_annual = 0.0
    excess_returns = {}
    if "sw_power" in bench_rets_dict and len(bench_rets_dict["sw_power"]) == len(ls_rets_list):
        bm_arr = np.array(bench_rets_dict["sw_power"])
        mask = np.isfinite(ls_rets) & np.isfinite(bm_arr)
        if mask.sum() > 10:
            beta = float(np.cov(ls_rets[mask], bm_arr[mask])[0, 1] / np.var(bm_arr[mask]))
            alpha_per_period = float(np.mean(ls_rets[mask]) - beta * np.mean(bm_arr[mask]))
            alpha_annual = float(alpha_per_period * (252 / REBALANCE_FREQ))

    for bm_name in benchmarks.keys():
        if len(bench_rets_dict.get(bm_name, [])) == len(ls_rets_list):
            bm_total = bench_navs.get(bm_name, [1.0])[-1] - 1
            excess_returns[bm_name] = float(total_ret - bm_total)

    top_hit_mean = float(np.mean(top_hit_list)) if top_hit_list else 0

    elapsed = time.time() - t0

    # 输出结果
    print(f"\n[4/5] 回测结果汇总")
    print("=" * 60)
    print(f"  总收益:        {total_ret*100:.2f}%")
    print(f"  年化收益:      {annual_ret*100:.2f}%")
    print(f"  波动率:        {volatility*100:.2f}%")
    print(f"  夏普比率:      {sharpe:.2f}")
    print(f"  索提诺比率:    {sortino:.2f}")
    print(f"  最大回撤:      {max_dd*100:.2f}%")
    print(f"  卡尔玛比率:    {calmar:.2f}")
    print(f"  胜率:          {win_rate*100:.1f}%")
    print(f"  VaR(95%):      {var95*100:.2f}%")
    print(f"  CVaR(95%):     {cvar95*100:.2f}%")
    print(f"  Beta(申万电力): {beta:.3f}")
    print(f"  Alpha(年化):   {alpha_annual*100:.2f}%")
    print(f"  IC均值:        {ic_mean:.4f}")
    print(f"  ICIR:          {icir:.2f}")
    print(f"  IC胜率:        {ic_win*100:.1f}%")
    print(f"  Rank IC均值:   {rank_ic_mean:.4f}")
    print(f"  Rank ICIR:     {rank_icir:.2f}")
    print(f"  Top组命中率:   {top_hit_mean*100:.1f}%")
    print(f"  调仓次数:      {n_periods}")
    print(f"  股票数量:      {len(stock_codes)}")
    print(f"  耗时:          {elapsed:.1f}秒")

    print(f"\n  年度收益:")
    for year, ret in sorted(yearly_returns.items()):
        print(f"    {year}: {ret*100:.2f}%")

    print(f"\n  五分组年化收益:")
    for g in range(1, 6):
        print(f"    Q{g}: {quintile_annual[g]*100:.2f}%")

    # 保存结果
    print(f"\n[5/5] 保存结果...")
    result = {
        "model": "LSTM",
        "model_params": {
            "hidden_dim": LSTM_HIDDEN,
            "num_layers": LSTM_LAYERS,
            "dropout": LSTM_DROPOUT,
            "epochs": LSTM_EPOCHS,
            "seq_len": SEQ_LEN,
            "batch_size": LSTM_BATCH_SIZE,
            "learning_rate": LSTM_LR,
        },
        "ls_metrics": {
            "total_return": total_ret,
            "annual_return": annual_ret,
            "volatility": volatility,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "calmar": calmar,
            "sortino": sortino,
            "var95": var95,
            "cvar95": cvar95,
            "win_rate": win_rate,
        },
        "lo_metrics": {"total_return": lo_nav[-1] - 1},
        "eq_metrics": {"total_return": eq_nav[-1] - 1},
        "ic_metrics": {
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "icir": icir,
            "ic_win_rate": ic_win,
            "rank_ic_mean": rank_ic_mean,
            "rank_ic_std": rank_ic_std,
            "rank_icir": rank_icir,
            "n_dates": len(ic_list),
        },
        "hit_metrics": {
            "top_hit_rate_mean": top_hit_mean,
            "bottom_hit_rate_mean": 0.0,
        },
        "excess_returns": excess_returns,
        "beta_sw_power": beta,
        "alpha_annual_sw_power": alpha_annual,
        "n_rebalance": n_periods,
        "n_stocks": len(stock_codes),
        "elapsed_seconds": elapsed,
        "yearly_returns": yearly_returns,
        "quintile_annual": quintile_annual,
    }

    out_path = os.path.join(OUTPUT_DIR, "lstm_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=float)

    nav_df = pd.DataFrame({
        "date": nav_dates,
        "nav": ls_nav[1:],
        "lo_nav": lo_nav[1:],
        "eq_nav": eq_nav[1:],
    })
    for bm_name, bn in bench_navs.items():
        nav_df[f"{bm_name}_nav"] = bn[1:] if len(bn) > 1 else bn
    nav_df.to_csv(os.path.join(OUTPUT_DIR, "lstm_nav.csv"), index=False)

    print(f"  结果已保存到: {out_path}")
    print("\n完成!")


if __name__ == "__main__":
    run_backtest()
