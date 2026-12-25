# -*- coding: utf-8 -*-
"""
01_Ridge线性回归
========================================
线性回归基准模型
- 使用Ridge回归（L2正则化）
- 一次性训练（训练集训练，测试集评估）
- CC-5截面多空回测
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

import sys
sys.path.insert(0, '.')
from _utils import import_module
_data = import_module('00_数据预处理.py')
load_and_preprocess = _data.load_and_preprocess
FACTOR_COLS = _data.FACTOR_COLS
LABEL_COL = _data.LABEL_COL
HOLD_DAYS = _data.HOLD_DAYS
COST_PER_SIDE = _data.COST_PER_SIDE


def cc5_backtest(test_df, pred_col, label_col=LABEL_COL, hold_days=HOLD_DAYS,
                 cost=COST_PER_SIDE, n_groups=5):
    """
    CC-5截面多空回测
    每hold_days个交易日调仓一次，五分组多空
    
    参数:
        test_df: 测试集数据
        pred_col: 预测值列名
        label_col: 真实收益列名
        hold_days: 持有天数
        cost: 单边成本
        n_groups: 分组数
    
    返回: dict with nav, dates, rets, metrics
    """
    # 去掉空值
    clean = test_df.dropna(subset=[pred_col, label_col]).copy()
    
    # 按日期分组，取每hold_days天的第一天作为调仓日
    clean['day_rank'] = clean.groupby('trade_date').ngroup()
    rebalance = clean[clean['day_rank'] % hold_days == 0]
    
    rets, dates = [], []
    ics = []
    q_rets = {i: [] for i in range(n_groups)}
    
    for date, group in rebalance.groupby('trade_date'):
        if len(group) < 10:
            continue
        
        # 计算IC（Rank IC）
        ic = spearmanr(group[pred_col], group[label_col])[0]
        if not np.isnan(ic):
            ics.append(ic)
        
        # 五分组
        ranks = group[pred_col].rank(method='first')
        quantile = pd.qcut(ranks, n_groups, labels=False)
        
        # 每组收益
        for i in range(n_groups):
            ret = group.loc[quantile == i, label_col].mean()
            if np.isfinite(ret):
                q_rets[i].append(ret)
        
        # 多空收益（做多Qn-1，做空Q0）
        long_ret = group.loc[quantile == n_groups - 1, label_col].mean()
        short_ret = group.loc[quantile == 0, label_col].mean()
        
        if pd.isna(long_ret) or pd.isna(short_ret):
            continue
        
        # 扣除成本（多空各单边）
        net_ret = (long_ret - cost) - (short_ret + cost)
        rets.append(net_ret)
        dates.append(date)
    
    rets = np.array(rets)
    n_periods = len(rets)
    nav = np.cumprod(1 + rets)
    nav_full = np.concatenate([[1.0], nav])
    dates_full = [dates[0]] + dates
    
    # ===== 计算指标 =====
    total_ret = nav[-1] - 1
    annual_ret = nav[-1] ** (252 / (hold_days * n_periods)) - 1
    volatility = rets.std() * np.sqrt(252 / hold_days)
    sharpe = annual_ret / volatility if volatility > 0 else np.nan
    
    # 最大回撤
    peak = np.maximum.accumulate(nav)
    max_dd = (nav / peak - 1).min()
    calmar = annual_ret / abs(max_dd) if max_dd != 0 else np.nan
    
    win_rate = (rets > 0).mean()
    
    # IC指标
    ic_mean = np.mean(ics) if ics else np.nan
    ic_std = np.std(ics) if ics else np.nan
    icir = ic_mean / (ic_std + 1e-12) * np.sqrt(252 / hold_days)
    ic_win = (np.array(ics) > 0).mean() if ics else np.nan
    
    # 五分组年化
    q_annual = []
    for i in range(n_groups):
        avg = np.nanmean(q_rets[i]) if q_rets[i] else np.nan
        q_annual.append((1 + avg) ** (252 / hold_days) - 1)
    
    metrics = {
        'total_return': total_ret,
        'annual_return': annual_ret,
        'volatility': volatility,
        'sharpe': sharpe,
        'max_drawdown': max_dd,
        'calmar': calmar,
        'win_rate': win_rate,
        'ic_mean': ic_mean,
        'ic_std': ic_std,
        'icir': icir,
        'ic_win': ic_win,
        'n_periods': n_periods,
        'q_annual': q_annual,
    }
    
    return {
        'nav': nav_full,
        'dates': dates_full,
        'rets': rets,
        'metrics': metrics,
    }


def run_ridge(train_df, test_df, alpha=10.0):
    """
    训练Ridge模型并回测
    """
    print(f"\n{'='*60}")
    print(f"Ridge线性回归 (alpha={alpha})")
    print(f"{'='*60}")
    
    # 去掉标签为空的样本
    train_clean = train_df.dropna(subset=FACTOR_COLS + [LABEL_COL])
    print(f"训练样本: {len(train_clean):,} 行")
    
    # 训练模型
    model = Ridge(alpha=alpha)
    model.fit(train_clean[FACTOR_COLS], train_clean[LABEL_COL])
    print(f"模型训练完成 ✓")
    
    # 预测
    test_df = test_df.copy()
    test_df['pred'] = model.predict(test_df[FACTOR_COLS])
    
    # 回测
    result = cc5_backtest(test_df, 'pred')
    m = result['metrics']
    
    print(f"\n回测结果:")
    print(f"  总收益:    {m['total_return']*100:.2f}%")
    print(f"  年化收益:  {m['annual_return']*100:.2f}%")
    print(f"  夏普比率:  {m['sharpe']:.2f}")
    print(f"  最大回撤:  {m['max_drawdown']*100:.2f}%")
    print(f"  胜率:      {m['win_rate']*100:.1f}%")
    print(f"  Rank IC:   {m['ic_mean']:.4f}")
    print(f"  ICIR:      {m['icir']:.2f}")
    print(f"  调仓次数:  {m['n_periods']}")
    
    return model, result


if __name__ == '__main__':
    # 加载数据
    train_df, val_df, test_df, scaler = load_and_preprocess()
    
    # 训练并回测
    model, result = run_ridge(train_df, test_df, alpha=10.0)
    
    print("\n✓ Ridge模型完成")
