# -*- coding: utf-8 -*-
"""
02_XGBoost一次性训练
========================================
XGBoost梯度提升树模型
- 一次性训练（训练集训练，验证集早停）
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


def run_xgboost_once(train_df, val_df, test_df):
    """
    XGBoost一次性训练
    使用验证集早停，防止过拟合
    """
    print(f"\n{'='*60}")
    print("XGBoost (一次性训练)")
    print(f"{'='*60}")
    
    # 清洗数据
    train_clean = train_df.dropna(subset=FACTOR_COLS + [LABEL_COL])
    val_clean = val_df.dropna(subset=FACTOR_COLS + [LABEL_COL])
    print(f"训练样本: {len(train_clean):,} 行")
    print(f"验证样本: {len(val_clean):,} 行")
    
    # 构建DMatrix
    dtrain = xgb.DMatrix(
        train_clean[FACTOR_COLS].values,
        label=train_clean[LABEL_COL].values,
        feature_names=FACTOR_COLS
    )
    dval = xgb.DMatrix(
        val_clean[FACTOR_COLS].values,
        label=val_clean[LABEL_COL].values,
        feature_names=FACTOR_COLS
    )
    dtest = xgb.DMatrix(
        test_df[FACTOR_COLS].values,
        feature_names=FACTOR_COLS
    )
    
    # 模型参数
    params = {
        'objective': 'reg:squarederror',    # 回归任务
        'learning_rate': 0.05,              # 学习率
        'max_depth': 5,                     # 树最大深度
        'min_child_weight': 30,             # 叶子节点最小样本权重
        'subsample': 0.8,                   # 行采样比例
        'colsample_bytree': 0.8,            # 列采样比例
        'reg_alpha': 0.1,                   # L1正则化
        'reg_lambda': 1.0,                  # L2正则化
        'seed': 42,
        'tree_method': 'hist',              # 快速直方图算法
        'verbosity': 0,
    }
    
    print("训练模型（早停）...")
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=30,           # 验证集30轮不提升则停止
        verbose_eval=100,
    )
    
    print(f"最佳迭代轮数: {model.best_iteration}")
    print(f"最佳验证RMSE: {model.best_score:.6f}")
    
    # 预测
    test_df = test_df.copy()
    test_df['pred'] = model.predict(dtest)
    
    # 因子重要性
    importance = model.get_score(importance_type='gain')
    imp_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    print(f"\n因子重要性Top5:")
    for feat, val in imp_sorted[:5]:
        print(f"  {feat:<30s} {val:.2f}")
    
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
    
    return model, result, importance


if __name__ == '__main__':
    # 加载数据
    train_df, val_df, test_df, scaler = load_and_preprocess()
    
    # 训练并回测
    model, result, importance = run_xgboost_once(train_df, val_df, test_df)
    
    print("\n✓ XGBoost一次性训练完成")
