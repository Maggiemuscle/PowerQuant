"""
阶段C：全量 109 只股票批量执行
策略：主进程拆分 CSV -> 单进程顺序执行单股 -> 汇总 JSON/CSV
"""
import os
import json
import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import lightgbm as lgb
from scipy import stats

warnings.filterwarnings("ignore")

# ======================== 路径与常量 ========================
BASE_DIR = r"d:\基于电力股价预测与多空策略回测的研究"
DATA_PATH = os.path.join(BASE_DIR, "数据源整合备份", "05_FeatureMatrix", "feature_matrix_final_v2.csv")
OUT_ROOT = os.path.join(BASE_DIR, "全量109只股票实验")
RESULT_DIR = os.path.join(OUT_ROOT, "results")
WF_DIR = os.path.join(OUT_ROOT, "walk_forward")
MODEL_DIR = os.path.join(OUT_ROOT, "models")
TMP_DATA_DIR = os.path.join(OUT_ROOT, "_tmp_stock_data")

TARGET = "label_5d"
SEQ_LEN = 20
PREDICT_HORIZON = 5
TRAIN_WINDOW = 60
VAL_WINDOW = 20
MIN_SAMPLES_LGBM = 10
SIGNAL_WINDOW = 20
SIGNAL_THRESHOLD = 0.5
COST_BUY = 0.00081
COST_SELL = 0.00131
INITIAL_CAPITAL = 1_000_000
MIN_UNIT = 100
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

for d in [OUT_ROOT, RESULT_DIR, WF_DIR, MODEL_DIR, TMP_DATA_DIR]:
    os.makedirs(d, exist_ok=True)

FEATURE_COLS = [
    "rsi_14", "macd_dif", "macd_dea", "macd_bar", "kdj_k", "kdj_d", "kdj_j",
    "boll_bandwidth", "boll_pctb", "boll_mid", "ma_cross_short", "ma_cross_long",
    "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "realized_vol_20", "garch_vol", "atr_14", "amihud_illiq_20", "turnover_change",
    "pe_ttm", "pb", "ps_ttm", "roe", "revenue_growth", "netprofit_growth",
    "coal_yoy", "gen_growth", "elec_ppi_yoy", "cpi_yoy", "ppi_yoy", "pmi", "m2_yoy", "lpr_1y", "gdp_yoy"
]
MACRO_KEYS = ["gdp", "cpi", "ppi", "pmi", "m2", "lpr", "coal", "gen", "elec_ppi"]


# ======================== 模型定义 ========================
class LSTMAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout, bidirectional=False
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=1)
        context = torch.sum(lstm_out * attn_weights.unsqueeze(-1), dim=1)
        return self.fc(context).squeeze(-1)


# ======================== 工具函数 ========================
def make_sequence(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len + 1):
        Xs.append(X[i:i + seq_len])
        ys.append(y[i + seq_len - 1])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def walk_forward_indices(n, train_window=TRAIN_WINDOW, val_window=VAL_WINDOW, step=PREDICT_HORIZON):
    indices = []
    start = max(train_window, SEQ_LEN + PREDICT_HORIZON)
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


def dm_test(e1, e2, h=1, power=2):
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    d = (np.abs(e1) ** power) - (np.abs(e2) ** power)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"dm_stat": 0.0, "p_value": 1.0, "n": n}
    gamma = np.zeros(h)
    gamma[0] = np.mean(d ** 2)
    for k in range(1, h):
        if n - k > 0:
            gamma[k] = np.mean(d[k:] * d[:-k]) + np.mean(d[:-k] * d[k:])
        else:
            gamma[k] = 0.0
    var_d = gamma[0] + 2 * np.sum(gamma[1:])
    var_d = max(var_d, 1e-12)
    dm_stat = np.mean(d) / np.sqrt(var_d / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return {"dm_stat": float(dm_stat), "p_value": float(p_value), "n": n}


# ======================== 单股流程 ========================
def run_single_stock(stock_code, data_path=None):
    stock_code = str(stock_code).zfill(6)
    if data_path is None:
        data_path = os.path.join(TMP_DATA_DIR, f"{stock_code}.csv")
    df = pd.read_csv(data_path)
    if df.empty:
        return {"stock_code": stock_code, "error": "no_data"}

    df = df.sort_values("trade_date").reset_index(drop=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        return {"stock_code": stock_code, "error": f"missing features: {missing}"}

    X = df[FEATURE_COLS].values.copy()
    y_main = df[TARGET].values.copy()
    dates = df["trade_date"].values
    open_prices = df["open"].values if "open" in df.columns else np.full(len(df), np.nan)
    if np.isnan(open_prices).all():
        return {"stock_code": stock_code, "error": "missing open price"}

    macro_idx = [FEATURE_COLS.index(c) for c in FEATURE_COLS if any(k in c for k in MACRO_KEYS)]
    if macro_idx:
        macro_data = X[:, macro_idx]
        macro_data = pd.DataFrame(macro_data).ffill().bfill().fillna(0).values
        X[:, macro_idx] = macro_data
    col_means = np.nanmean(X, axis=0)
    inds = np.where(np.isnan(X))
    X[inds] = np.take(col_means, inds[1])

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    wf_indices = walk_forward_indices(len(df))
    all_preds = np.full(len(df), np.nan)
    all_true = np.full(len(df), np.nan)
    wf_details = []

    for fold_idx, (tr_s, tr_e, val_s, val_e) in enumerate(wf_indices, 1):
        train_size = tr_e - tr_s
        use_lstm = train_size >= (SEQ_LEN + PREDICT_HORIZON)
        model_path = os.path.join(MODEL_DIR, f"{stock_code}_fold{fold_idx:03d}.pt")

        if use_lstm:
            X_train_raw = X[tr_s:tr_e]
            y_train_raw = y_main[tr_s:tr_e]
            X_val_raw = X[val_s:val_e]
            y_val_raw = y_main[val_s:val_e]

            X_train_seq, y_train_seq = make_sequence(X_train_raw, y_train_raw, SEQ_LEN)
            X_val_seq, y_val_seq = make_sequence(X_val_raw, y_val_raw, SEQ_LEN)

            if len(X_train_seq) == 0 or len(X_val_seq) == 0:
                continue

            train_ds = TensorDataset(
                torch.tensor(X_train_seq, dtype=torch.float32),
                torch.tensor(y_train_seq, dtype=torch.float32)
            )
            val_ds = TensorDataset(
                torch.tensor(X_val_seq, dtype=torch.float32),
                torch.tensor(y_val_seq, dtype=torch.float32)
            )
            train_loader = DataLoader(train_ds, batch_size=max(2, min(64, len(X_train_seq))), shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=max(2, len(X_val_seq)), shuffle=False)

            model = LSTMAttention(X.shape[1], hidden_dim=64, num_layers=2, dropout=0.2)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
            criterion = nn.MSELoss()

            best_val_mse = float("inf")
            patience = 8
            patience_counter = 0

            for epoch in range(60):
                model.train()
                for xb, yb in train_loader:
                    optimizer.zero_grad()
                    pred = model(xb)
                    loss = criterion(pred, yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()

                model.eval()
                val_preds = []
                val_trues = []
                with torch.no_grad():
                    for xb, yb in val_loader:
                        p = model(xb)
                        val_preds.append(p.numpy())
                        val_trues.append(yb.numpy())
                if len(val_preds) == 0:
                    continue
                val_preds = np.concatenate(val_preds)
                val_trues = np.concatenate(val_trues)
                mask = np.isfinite(val_preds) & np.isfinite(val_trues)
                if mask.sum() == 0:
                    continue
                val_preds = val_preds[mask]
                val_trues = val_trues[mask]
                val_mse = mean_squared_error(val_trues, val_preds)

                if val_mse < best_val_mse:
                    best_val_mse = val_mse
                    patience_counter = 0
                    torch.save(model.state_dict(), model_path)
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location="cpu"))
            model.eval()

            test_seq, _ = make_sequence(X[val_s:val_e], y_main[val_s:val_e], SEQ_LEN)
            if len(test_seq) == 0:
                continue
            test_ds = TensorDataset(torch.tensor(test_seq, dtype=torch.float32))
            test_loader = DataLoader(test_ds, batch_size=max(2, len(test_seq)), shuffle=False)
            preds = []
            with torch.no_grad():
                for (xb,) in test_loader:
                    preds.append(model(xb).numpy())
            preds = np.concatenate(preds)
            valid_len = len(preds)
            offset = val_s + SEQ_LEN - 1
            all_preds[offset:offset + valid_len] = preds
            all_true[offset:offset + valid_len] = y_main[offset:offset + valid_len]

            wf_details.append({
                "fold": fold_idx,
                "model": "lstm",
                "train_range": [str(dates[tr_s])[:10], str(dates[tr_e - 1])[:10]],
                "val_range": [str(dates[val_s])[:10], str(dates[min(val_e - 1, len(dates) - 1)])[:10]],
                "val_mse": float(best_val_mse) if np.isfinite(best_val_mse) else None,
                "samples": int(valid_len)
            })
        else:
            if (val_e - val_s) < MIN_SAMPLES_LGBM:
                continue
            X_train = X[tr_s:tr_e]
            y_train = y_main[tr_s:tr_e]
            X_val = X[val_s:val_e]
            y_val = y_main[val_s:val_e]

            lgb_model = lgb.LGBMRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED
            )
            lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            preds = lgb_model.predict(X_val)
            valid_len = len(preds)
            offset = val_s
            all_preds[offset:offset + valid_len] = preds
            all_true[offset:offset + valid_len] = y_main[offset:offset + valid_len]

            wf_details.append({
                "fold": fold_idx,
                "model": "lightgbm",
                "train_range": [str(dates[tr_s])[:10], str(dates[tr_e - 1])[:10]],
                "val_range": [str(dates[val_s])[:10], str(dates[min(val_e - 1, len(dates) - 1)])[:10]],
                "val_mse": float(mean_squared_error(y_val, preds)) if len(y_val) > 0 else None,
                "samples": int(valid_len)
            })

    valid_mask = np.isfinite(all_preds) & np.isfinite(all_true)
    preds = all_preds[valid_mask]
    truth = all_true[valid_mask]
    wdates = [str(d) for d, m in zip(dates, valid_mask) if m]
    wprices = open_prices[valid_mask]

    if len(preds) == 0 or len(wdates) == 0:
        return {"stock_code": stock_code, "error": "no_valid_predictions"}

    # 单股多空回测
    position = 0.0
    capital = INITIAL_CAPITAL
    entry_price = 0.0
    nav = []
    trade_log = []

    for i in range(len(preds)):
        price = wprices[i]
        if i < SIGNAL_WINDOW:
            nav.append(capital)
            continue
        hist_preds = preds[i - SIGNAL_WINDOW:i]
        pred_mean = np.mean(hist_preds)
        pred_std = np.std(hist_preds)
        z_score = (preds[i] - pred_mean) / (pred_std + 1e-9)
        target = 0.0
        if z_score > SIGNAL_THRESHOLD:
            target = 1.0
        elif z_score < -SIGNAL_THRESHOLD:
            target = -1.0

        delta = target - position
        if abs(delta) > 1e-9:
            if delta > 0:
                if position < 0:
                    capital += abs(position) * entry_price * (1 - COST_SELL)
                cost = price * (1 + COST_BUY)
                capital -= delta * cost * MIN_UNIT
                entry_price = price
            else:
                if position > 0:
                    capital += position * entry_price * (1 - COST_SELL)
                cost = price * (1 - COST_SELL)
                capital += abs(delta) * cost * MIN_UNIT
                entry_price = price
            position = target
            trade_log.append({
                "date": wdates[i],
                "action": "buy" if delta > 0 else "sell",
                "position": float(position),
                "price": float(price),
                "capital": float(capital),
                "z_score": float(z_score)
            })

        if position > 0:
            current_nav = capital + position * price * MIN_UNIT
        elif position < 0:
            current_nav = capital + position * (entry_price - price) * MIN_UNIT
        else:
            current_nav = capital
        nav.append(current_nav)

    nav = np.array(nav, dtype=np.float64)
    if len(nav) > 1:
        rets = np.diff(nav) / np.abs(nav[:-1])
        total_return = float(nav[-1] / nav[0] - 1)
        annual_return = float((1 + total_return) ** (252 / max(len(rets), 1)) - 1)
        volatility = float(np.std(rets, ddof=1) * math.sqrt(252))
        sharpe = float(annual_return / volatility) if volatility > 1e-12 else 0.0
        cum = np.maximum.accumulate(nav)
        drawdown = (nav - cum) / cum
        max_dd = float(np.min(drawdown)) if len(drawdown) else 0.0
        calmar = float(annual_return / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0
        neg_rets = rets[rets < 0]
        sortino = float(annual_return / (np.std(neg_rets, ddof=1) * math.sqrt(252))) if len(neg_rets) and np.std(neg_rets, ddof=1) > 1e-12 else 0.0
        var95 = float(np.percentile(rets, 5))
        cvar95 = float(np.mean(rets[rets <= var95])) if np.any(rets <= var95) else 0.0
    else:
        total_return = annual_return = volatility = sharpe = max_dd = calmar = sortino = var95 = cvar95 = 0.0

    rw_errors = truth - 0.0
    model_errors = truth - preds
    dm = dm_test(model_errors, rw_errors)

    result = {
        "stock_code": stock_code,
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "data_shape": [int(x) for x in df.shape],
        "walk_forward_folds": len(wf_details),
        "ic": ic(preds, truth),
        "rank_ic": rank_ic(preds, truth),
        "mse": float(mean_squared_error(truth, preds)),
        "total_return": total_return,
        "annual_return": annual_return,
        "volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "sortino": sortino,
        "var95": var95,
        "cvar95": cvar95,
        "dm_stat": dm["dm_stat"],
        "dm_p_value": dm["p_value"],
        "trade_count": len(trade_log),
        "nav_series": [float(x) for x in nav.tolist()],
        "trade_log": trade_log
    }

    with open(os.path.join(RESULT_DIR, f"{stock_code}_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(os.path.join(WF_DIR, f"{stock_code}_wf.json"), "w", encoding="utf-8") as f:
        json.dump({
            "stock_code": stock_code,
            "predictions": {"dates": wdates, "pred": preds.tolist(), "true": truth.tolist()},
            "walk_forward_details": wf_details
        }, f, ensure_ascii=False, indent=2)

    return result


# ======================== 批量执行 ========================
def get_all_stock_codes():
    df = pd.read_csv(DATA_PATH)
    codes = sorted(df["stock_code"].astype(str).str.zfill(6).unique())
    return codes


def prepare_stock_csvs(codes):
    df = pd.read_csv(DATA_PATH)
    df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
    for code in codes:
        sub = df[df["stock_code"] == code].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("trade_date").reset_index(drop=True)
        sub.to_csv(os.path.join(TMP_DATA_DIR, f"{code}.csv"), index=False, encoding="utf-8-sig")


def main():
    codes = get_all_stock_codes()
    print(f"阶段C：全量实验，共 {len(codes)} 只股票，顺序单进程执行")
    prepare_stock_csvs(codes)

    summary = []
    for idx, code in enumerate(codes, 1):
        print(f"[{idx}/{len(codes)}] 正在处理 {code} ...")
        try:
            res = run_single_stock(code, os.path.join(TMP_DATA_DIR, f"{code}.csv"))
            summary.append(res)
            if "error" in res:
                print(f"[失败] {code}: {res['error']}")
            else:
                print(f"[完成] {code}: ic={res['ic']:.4f}, sharpe={res['sharpe']:.4f}, ret={res['total_return']:.4f}")
        except Exception as e:
            print(f"[异常] {code}: {e}")
            summary.append({"stock_code": code, "error": str(e)})

    # 清理临时数据
    for code in codes:
        p = os.path.join(TMP_DATA_DIR, f"{code}.csv")
        if os.path.exists(p):
            os.remove(p)

    # 汇总输出
    summary_path = os.path.join(OUT_ROOT, "stage_c_full_109_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    success = [s for s in summary if "error" not in s]
    if success:
        df_summary = pd.DataFrame([
            {
                "stock_code": s["stock_code"],
                "ic": s["ic"],
                "rank_ic": s["rank_ic"],
                "mse": s["mse"],
                "total_return": s["total_return"],
                "annual_return": s["annual_return"],
                "volatility": s["volatility"],
                "sharpe": s["sharpe"],
                "max_drawdown": s["max_drawdown"],
                "calmar": s["calmar"],
                "sortino": s["sortino"],
                "var95": s["var95"],
                "cvar95": s["cvar95"],
                "dm_stat": s["dm_stat"],
                "dm_p_value": s["dm_p_value"],
                "trade_count": s["trade_count"],
                "walk_forward_folds": s["walk_forward_folds"]
            }
            for s in success
        ])
        csv_path = os.path.join(OUT_ROOT, "stage_c_full_109_summary.csv")
        df_summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"阶段C汇总已保存: {summary_path}, {csv_path}")
        print(f"成功 {len(success)}/{len(codes)}")
        print(df_summary.to_string(index=False))
    else:
        print("阶段C无成功结果，请检查错误日志")


if __name__ == "__main__":
    main()
