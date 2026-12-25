# -*- coding: utf-8 -*-
"""
03_XGBoost滚动训练
========================================
XGBoost梯度提升树（滚动训练版）
- Walk-forward滚动训练
- 每5个交易日重新训练一次
- 训练窗口：最近252个交易日（约1年）
- CC-5截面多空回测
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import xgboost as xgb

import sys
sys.path.insert(0, '.')
from _utils import import_module
_data = import_module('00_数据预处理.py')
load_and_preprocess = _data.load_and_preprocess
FACTOR_COLS = _data.FACTOR_COLS
LABEL_COL = _data.LABEL_COL
HOLD_DAYS = _data.HOLD_DAYS
COST_PER_SIDE = _data.COST_PER_SIDE
_ridge = import_module('01_Ridge线性回归.py')
cc5_backtest = _ridge.cc5_backtest


def run_xgboost_rolling(train_val_df, test_df, window_days=252):
    """
    XGBoost滚动训练（Walk-forward）
    
    参数:
        train_val_df: 训练+验证数据（用于第一个窗口）
        test_df: 测试数据
        window_days: 训练窗口天数（约1年）
    """
    print(f"\n{'='*60}")
    print(f"XGBoost (滚动训练, 窗口={window_days}天)")
    print(f"{'='*60}")
    
    # 合并所有数据用于滚动（只用因子和标签）
    all_data = pd.concat([train_val_df, test_df], axis=0)
    all_data = all_data.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    
    # 找出测试期内的所有调仓日
    test_dates = sorted(test_df['trade_date'].unique())
    test_clean = test_df.dropna(subset=FACTOR_COLS + [LABEL_COL]).copy()
    test_clean['day_rank'] = test_clean.groupby('trade_date').ngroup()
    rebalance_dates = sorted(test_clean[test_clean['day_rank'] % HOLD_DAYS == 0]['trade_date'].unique())
    
    print(f"调仓次数: {len(rebalance_dates)}")
    
    # XGBoost参数
    params = {
        'objective': 'reg:squarederror',
        'learning_rate': 0.05,
        'max_depth': 5,
        'min_child_weight': 30,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'seed': 42,
        'tree_method': 'hist',
        'verbosity': 0,
    }
    
    all_predictions = {}  # date -> {code6: pred}
    
    print("滚动训练中...")
    for i, rebal_date in enumerate(rebalance_dates):
        if (i + 1) % 20 == 0:
            print(f"  进度: {i+1}/{len(rebalance_dates)} ({(i+1)/len(rebalance_dates)*100:.0f}%)")
        
        # 训练窗口：调仓日之前的window_days天
        window_start = rebal_date - pd.Timedelta(days=window_days)
        train_window = all_data[
            (all_data['trade_date'] < rebal_date) &
            (all_data['trade_date'] >= window_start)
        ].dropna(subset=FACTOR_COLS + [LABEL_COL])
        
        if len(train_window) < 100:
            continue
        
        # 窗口内标准化
        train_mean = train_window[FACTOR_COLS].mean()
        train_std = train_window[FACTOR_COLS].std()
        train_std[train_std < 1e-12] = 1.0
        
        X_train = (train_window[FACTOR_COLS] - train_mean) / train_std
        y_train = train_window[LABEL_COL].values
        
        # 训练（固定轮数，不用早停——滚动窗口小，早停不稳定）
        dtrain = xgb.DMatrix(X_train.values, label=y_train, feature_names=FACTOR_COLS)
        model = xgb.train(params, dtrain, num_boost_round=100, verbose_eval=False)
        
        # 预测当日
        day_data = all_data[all_data['trade_date'] == rebal_date].dropna(subset=FACTOR_COLS)
        if len(day_data) < 10:
            continue
        
        X_day = (day_data[FACTOR_COLS] - train_mean) / train_std
        dday = xgb.DMatrix(X_day.values, feature_names=FACTOR_COLS)
        preds = model.predict(dday)
        
        date_str = pd.Timestamp(rebal_date)
        all_predictions[date_str] = dict(zip(day_data['code6'].values, preds))
    
    print(f"完成滚动训练，共 {len(all_predictions)} 个调仓日")
    
    # ===== 组装回测数据 =====
    print("组装回测结果...")
    rows = []
    for date, pred_dict in all_predictions.items():
        for code, pred in pred_dict.items():
            rows.append({'trade_date': date, 'code6': code, 'pred': pred})
    
    pred_df = pd.DataFrame(rows)
    
    # 合并真实标签
    test_with_pred = test_df.merge(pred_df, on=['trade_date', 'code6'], how='inner')
    
    # 回测
    result = cc5_backtest(test_with_pred, 'pred')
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
    
    return result


if __name__ == '__main__':
    # 加载数据
    train_df, val_df, test_df, scaler = load_and_preprocess()
    
    # 滚动训练（训练集+验证集作为初始历史）
    train_val = pd.concat([train_df, val_df], axis=0)
    result = run_xgboost_rolling(train_val, test_df, window_days=252)
    
    print("\n✓ XGBoost滚动训练完成")
