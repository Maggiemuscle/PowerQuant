# -*- coding: utf-8 -*-
"""
00_数据预处理
========================================
数据加载、标准化、样本划分
所有模型共享的数据准备逻辑
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ===== 配置 =====
DATA_PATH = r"..\..\炜健版\portfolio_data_src\model_ready_10f.csv"

# 10个因子（已做行业中性化处理）
FACTOR_COLS = [
    'amihud_illiq_20_adj',    # 非流动性因子
    'atr_14_adj',             # 平均真实波幅
    'momentum_20_adj',        # 20日动量
    'boll_bandwidth_adj',     # 布林带宽度
    'vol_price_corr_20_adj',  # 量价相关性
    'ma5_dev_adj',            # 5日均线偏离度
    'fin_receivable_turnover_adj',  # 应收账款周转率
    'dividend_yield_adj',     # 股息率
    'volume_adj',             # 成交量
    'turnover_adj',           # 换手率
]

LABEL_COL = 'label_cc_5_raw'  # 未来5日收益（CC-5标签）
HOLD_DAYS = 5                  # 持有期/调仓频率
COST_PER_SIDE = 0.003          # 单边交易成本（0.3%）


def load_and_preprocess(data_path=None):
    """
    加载数据并做预处理
    返回: train_df, val_df, test_df, scaler
    """
    if data_path is None:
        data_path = DATA_PATH
    
    print("加载数据...")
    df = pd.read_csv(data_path)
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    df['code6'] = df['stock_code'].astype(str).str.zfill(6)
    
    print(f"  总行数: {len(df):,}")
    print(f"  股票数: {df.stock_code.nunique()}")
    print(f"  日期范围: {df.trade_date.min().date()} ~ {df.trade_date.max().date()}")
    
    # 用训练集的均值和标准差做标准化（避免前视偏差）
    print("标准化...")
    train_mask = df['split'] == 'train'
    scaler = StandardScaler().fit(df.loc[train_mask, FACTOR_COLS])
    
    for split_name in ['train', 'val', 'test']:
        mask = df['split'] == split_name
        df.loc[mask, FACTOR_COLS] = scaler.transform(df.loc[mask, FACTOR_COLS])
    
    # 划分数据集
    train_df = df[df['split'] == 'train'].copy()
    val_df = df[df['split'] == 'val'].copy()
    test_df = df[df['split'] == 'test'].copy()
    
    print(f"  train: {len(train_df):,} 行 ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  val:   {len(val_df):,} 行 ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  test:  {len(test_df):,} 行 ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df, scaler


if __name__ == '__main__':
    train_df, val_df, test_df, scaler = load_and_preprocess()
    print("\n✓ 数据预处理完成")
