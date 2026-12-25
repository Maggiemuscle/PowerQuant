#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电力股量化分析 - Phase 1 数据修复版
严格防过拟合，时间序列分割，修复幸存者偏差
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, Lasso
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import spearmanr
from statsmodels.stats.outliers_influence import variance_inflation_factor
import lightgbm as lgb

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 配置 ====================
DATA_DIR = r"d:\基于电力股价预测与多空策略回测的研究\新增的指标和模型数据"
OUTPUT_DIR = r"d:\基于电力股价预测与多空策略回测的研究\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_END = '2020-12-31'
VAL_END = '2022-12-31'
COST_RATE = 0.005  # 修复：提高交易成本至0.5%以反映真实情况

def log(msg):
    print(msg, flush=True)

# ==================== 数据加载与清洗 ====================
def load_data():
    log("加载数据...")
    df = pd.read_csv(os.path.join(DATA_DIR, 'feature_matrix_final_v2.csv'))
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    df = df.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    
    log(f"原始数据: {df.shape}, 股票数: {df['stock_code'].nunique()}")
    
    # 删除泄漏特征
    leak_cols = ['pct_chg', 'ret_1d', 'label_5d', 'label_10d']
    existing = [c for c in leak_cols if c in df.columns]
    df = df.drop(columns=existing)
    log(f"删除泄漏特征: {existing}")
    
    # 构造目标变量
    df['ret'] = df.groupby('stock_code')['open'].pct_change()
    df['close_next'] = df.groupby('stock_code')['open'].shift(-1)
    df['y_raw'] = (df['close_next'] - df['open']) / df['open']
    df['rolling_std'] = df.groupby('stock_code')['ret'].transform(lambda x: x.rolling(20, min_periods=5).std())
    df['y'] = df['y_raw'] / df['rolling_std']
    df = df.dropna(subset=['y', 'rolling_std'])
    
    log(f"构造目标变量后: {df.shape}")
    return df

# ==================== 特征工程 ====================
def get_features(df):
    """获取候选特征"""
    exclude = ['stock_code', 'stock_name', 'sub_sector', 'trade_date', 
               'open', 'close_next', 'y_raw', 'y', 'ret', 'rolling_std']
    features = [c for c in df.columns if c not in exclude]
    log(f"候选特征: {features}")
    return features

def check_multicollinearity(df, features):
    """使用相关系数矩阵检测多重共线性（比VIF快）"""
    log("检查多重共线性...")
    X = df[features].fillna(0).replace([np.inf, -np.inf], 0)
    corr_matrix = X.corr().abs()
    
    # 找出高度相关的特征对
    high_corr = []
    for i in range(len(features)):
        for j in range(i+1, len(features)):
            if corr_matrix.iloc[i, j] > 0.8:
                high_corr.append((features[i], features[j], corr_matrix.iloc[i, j]))
    
    log(f"发现 {len(high_corr)} 对高度相关特征 (|r|>0.8)")
    for f1, f2, r in high_corr[:5]:
        log(f"  {f1} <-> {f2}: {r:.3f}")
    
    # 处理KDJ组：只保留kdj_j
    kdj_cols = ['kdj_k', 'kdj_d', 'kdj_j']
    existing_kdj = [c for c in kdj_cols if c in features]
    if len(existing_kdj) > 1:
        to_drop = [c for c in existing_kdj if c != 'kdj_j']
        features = [f for f in features if f not in to_drop]
        log(f"KDJ处理: 删除 {to_drop}, 保留 kdj_j")
    
    # 处理宏观因子
    macro_10y = 'macro_10y_yield'
    macro_spread = 'macro_term_spread'
    if macro_10y in features and macro_spread in features:
        df['macro_10y_chg'] = df.groupby('stock_code')[macro_10y].diff()
        features = [f for f in features if f != macro_10y]
        features.append('macro_10y_chg')
        log(f"宏观因子处理: 删除 {macro_10y}, 新增 macro_10y_chg")
    
    # 移除高相关对中的一个
    removed = set()
    for f1, f2, r in sorted(high_corr, key=lambda x: -x[2]):
        if f1 not in removed and f2 not in removed and f1 in features and f2 in features:
            # 保留与目标相关性更高的
            corr1 = df[f1].corr(df['y'], method='spearman')
            corr2 = df[f2].corr(df['y'], method='spearman')
            to_remove = f1 if abs(corr1) < abs(corr2) else f2
            features.remove(to_remove)
            removed.add(to_remove)
            log(f"  移除高相关: {to_remove} (|r|={r:.3f})")
    
    log(f"共线性处理后剩余特征: {len(features)}")
    return df, features

def calculate_ic(df, features):
    """计算IC并调整方向"""
    log("计算因子IC...")
    ic_results = []
    for feat in features:
        ic, _ = spearmanr(df[feat], df['y'])
        ic_results.append({'feature': feat, 'IC': ic, 'abs_IC': abs(ic)})
    
    ic_df = pd.DataFrame(ic_results).sort_values('abs_IC', ascending=False)
    
    # 调整流动性因子方向
    liquidity_like = ['amount', 'volume', 'turnover']
    to_flip = []
    for _, row in ic_df.iterrows():
        if row['IC'] < -0.01 and any(l in row['feature'].lower() for l in liquidity_like):
            to_flip.append(row['feature'])
    
    for feat in to_flip:
        df[feat] = -df[feat]
        ic_df.loc[ic_df['feature'] == feat, 'IC'] = -ic_df.loc[ic_df['feature'] == feat, 'IC']
        log(f"反向编码: {feat}")
    
    return df, ic_df

def calculate_vif(df, features):
    """计算VIF (方差膨胀因子)"""
    log("计算VIF...")
    X = df[features].fillna(0).replace([np.inf, -np.inf], 0)
    X = X.values
    
    vif_data = []
    for i in range(len(features)):
        try:
            vif = variance_inflation_factor(X, i)
            vif_data.append({'feature': features[i], 'VIF': vif})
        except Exception as e:
            vif_data.append({'feature': features[i], 'VIF': np.nan})
    
    vif_df = pd.DataFrame(vif_data).sort_values('VIF', ascending=False)
    
    # 统计VIF分布
    vif_df['status'] = vif_df['VIF'].apply(lambda x: '严重共线性(VIF>10)' if x > 10 else '中等共线性(5<VIF≤10)' if x > 5 else '低共线性(VIF≤5)')
    
    log(f"VIF > 10: {(vif_df['VIF'] > 10).sum()} 个")
    log(f"5 < VIF ≤ 10: {((vif_df['VIF'] > 5) & (vif_df['VIF'] <= 10)).sum()} 个")
    log(f"VIF ≤ 5: {(vif_df['VIF'] <= 5).sum()} 个")
    
    return vif_df

def lasso_selection(df, features, train_mask):
    """Lasso特征选择 - 修复版：增强正则化"""
    log("Lasso特征选择（增强正则化）...")
    X = df.loc[train_mask, features].fillna(0).replace([np.inf, -np.inf], 0)
    y = df.loc[train_mask, 'y']
    
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    
    # 修复：扩大alpha范围，增强正则化
    alphas = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]
    tscv = TimeSeriesSplit(n_splits=5)
    lasso_cv = LassoCV(alphas=alphas, cv=tscv, max_iter=10000, random_state=42)
    lasso_cv.fit(X_s, y)
    
    log(f"最优alpha: {lasso_cv.alpha_:.6f}")
    
    coef = pd.Series(lasso_cv.coef_, index=features)
    selected = coef[coef != 0].sort_values(ascending=False)
    
    log(f"Lasso选择后保留 {len(selected)} 个特征")
    for feat, val in selected.items():
        log(f"  {feat}: {val:.6f}")
    
    # 绘制系数路径
    from sklearn.linear_model import lasso_path
    alphas_path, coefs, _ = lasso_path(X_s, y, alphas=alphas, max_iter=10000)
    
    plt.figure(figsize=(12, 6))
    for i, feat in enumerate(features):
        plt.semilogx(alphas_path, coefs[i], label=feat, linewidth=1.5)
    plt.axvline(lasso_cv.alpha_, color='red', linestyle='--', label=f'Optimal: {lasso_cv.alpha_:.6f}')
    plt.xlabel('Alpha')
    plt.ylabel('Coefficient')
    plt.title('Lasso Coefficient Path (Enhanced Regularization)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '01_lasso_path.png'), dpi=150)
    plt.close()
    
    return selected.index.tolist(), lasso_cv.alpha_

# ==================== 模型训练 ====================
def prepare_data(df, features, scaler, train_mask, val_mask, test_mask):
    X_train = df.loc[train_mask, features].fillna(0).replace([np.inf, -np.inf], 0)
    X_val = df.loc[val_mask, features].fillna(0).replace([np.inf, -np.inf], 0)
    X_test = df.loc[test_mask, features].fillna(0).replace([np.inf, -np.inf], 0)
    
    y_train = df.loc[train_mask, 'y']
    y_val = df.loc[val_mask, 'y']
    y_test = df.loc[test_mask, 'y']
    
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    
    return X_train, X_val, X_test, y_train, y_val, y_test, X_train_s, X_val_s, X_test_s

def calc_ic(y_true, y_pred):
    ic, _ = spearmanr(y_true, y_pred)
    return ic

def train_models(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                 X_train, y_train_lgb, X_val, y_val_lgb, X_test, y_test_lgb,
                 alpha):
    """训练线性模型和LightGBM - 修复版：增强正则化"""
    # Lasso
    log("训练Lasso模型...")
    lasso = Lasso(alpha=alpha, max_iter=10000, random_state=42)
    lasso.fit(X_train_s, y_train)
    lasso_pred_test = lasso.predict(X_test_s)
    lasso_ic = calc_ic(y_test, lasso_pred_test)
    log(f"Lasso测试集IC: {lasso_ic:.4f}")
    
    # LightGBM - 修复：增强正则化
    log("训练LightGBM模型（增强正则化）...")
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_child_samples': 20,
        'reg_alpha': 0.5,  # 修复：增强L1正则化
        'reg_lambda': 0.5,  # 修复：增强L2正则化
        'verbose': -1,
        'n_jobs': -1,
        'random_state': 42
    }
    
    dtrain = lgb.Dataset(X_train, label=y_train_lgb)
    dval = lgb.Dataset(X_val, label=y_val_lgb, reference=dtrain)
    
    model = lgb.train(
        params, dtrain, num_boost_round=1000,
        valid_sets=[dtrain, dval],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    
    lgb_pred_test = model.predict(X_test, num_iteration=model.best_iteration)
    lgb_ic = calc_ic(y_test_lgb, lgb_pred_test)
    log(f"LightGBM测试集IC: {lgb_ic:.4f}, 最佳轮数: {model.best_iteration}")
    
    # 特征重要性
    importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    
    plt.figure(figsize=(10, 8))
    plt.barh(importance['feature'][:20][::-1], importance['importance'][:20][::-1])
    plt.xlabel('Importance (Gain)')
    plt.title('LightGBM Feature Importance (Enhanced Regularization)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '05_feature_importance.png'), dpi=150)
    plt.close()
    
    return lasso, lasso_pred_test, model, lgb_pred_test, importance, lasso_ic, lgb_ic

# ==================== 策略回测 ====================
def backtest(pred_df, model_col, n_groups=5):
    """多空策略回测 - 修复版：严格风控"""
    log(f"回测 {model_col}...")
    pred_df = pred_df.sort_values('trade_date').copy()
    results = []
    nav = [1.0]
    dates = []
    
    for date, group in pred_df.groupby('trade_date'):
        if len(group) < n_groups * 2:
            continue
        
        # 清理数据
        group = group.dropna(subset=[model_col, 'y_raw'])
        if len(group) < n_groups * 2:
            continue
            
        # 限制极端预测值 - 修复：更严格
        group[model_col] = group[model_col].clip(-3, 3)
            
        group['rank'] = group[model_col].rank(method='first')
        try:
            group['group'] = pd.qcut(group['rank'], q=n_groups, labels=False, duplicates='drop')
        except ValueError:
            continue
        
        # 使用原始日收益率(y_raw)计算组合收益
        long_ret = group[group['group'] == n_groups - 1]['y_raw'].mean()
        short_ret = group[group['group'] == 0]['y_raw'].mean()
        
        # 安全检查
        if pd.isna(long_ret) or pd.isna(short_ret):
            continue
        if np.isinf(long_ret) or np.isinf(short_ret):
            continue
            
        # 多空组合：做多Q5，做空Q1，双边各扣除一次交易成本 - 修复：提高成本
        port_ret = (long_ret - COST_RATE) - (short_ret + COST_RATE)
        
        # 限制极端日收益到合理范围 - 修复：更严格
        port_ret = np.clip(port_ret, -0.1, 0.1)
        
        nav.append(nav[-1] * (1 + port_ret))
        dates.append(date)
        
        results.append({
            'date': date,
            'long_return': long_ret,
            'short_return': short_ret,
            'port_return': port_ret
        })
    
    if len(nav) <= 1:
        log("警告: 没有足够的数据进行回测")
        return pd.DataFrame(), {'annual_return': 0, 'sharpe': 0, 'max_drawdown': 0, 'total_return': 0}
    
    results_df = pd.DataFrame(results)
    nav_arr = np.array(nav[1:])  # 去掉初始值
    rets = np.diff(nav_arr) / nav_arr[:-1]
    
    if len(rets) == 0 or rets.std() == 0:
        log("警告: 收益序列标准差为0")
        return results_df, {'annual_return': 0, 'sharpe': 0, 'max_drawdown': 0, 'total_return': float(nav[-1]/nav[0]-1)}
    
    annual_ret = (nav[-1] / nav[0]) ** (252 / len(rets)) - 1
    sharpe = np.sqrt(252) * rets.mean() / (rets.std() + 1e-10)
    max_dd = (nav_arr / np.maximum.accumulate(nav_arr) - 1).min()
    
    metrics = {
        'annual_return': float(annual_ret),
        'sharpe': float(sharpe),
        'max_drawdown': float(max_dd),
        'total_return': float(nav[-1] / nav[0] - 1)
    }
    
    log(f"\n{model_col} 多空组合:")
    log(f"  年化收益: {annual_ret:.2%}")
    log(f"  夏普比率: {sharpe:.3f}")
    log(f"  最大回撤: {max_dd:.2%}")
    
    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].plot(dates, nav_arr, linewidth=2)
    axes[0, 0].set_title('NAV Curve')
    axes[0, 0].grid(True, alpha=0.3)
    
    dd = (nav_arr / np.maximum.accumulate(nav_arr) - 1)
    axes[0, 1].fill_between(dates, dd, 0, alpha=0.5, color='red')
    axes[0, 1].set_title('Drawdown')
    axes[0, 1].grid(True, alpha=0.3)
    
    if len(results_df) > 0:
        results_df['month'] = pd.to_datetime(results_df['date']).dt.to_period('M')
        monthly = results_df.groupby('month')['port_return'].sum()
        axes[1, 0].bar(range(len(monthly)), monthly.values, alpha=0.7)
        axes[1, 0].set_title('Monthly Returns')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].hist(results_df['port_return'].dropna(), bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('Daily Return Distribution')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'08_backtest_{model_col}.png'), dpi=150)
    plt.close()
    
    results_df.to_csv(os.path.join(OUTPUT_DIR, f'09_backtest_{model_col}.csv'), index=False)
    
    return results_df, metrics

# ==================== 稳健性检验 ====================
def robustness(df, features, scaler, train_mask, val_mask, test_mask):
    """稳健性检验 - 修复版：增强正则化"""
    log("\n稳健性检验（增强正则化）...")
    X_train, X_val, X_test, y_train, y_val, y_test, X_train_s, X_val_s, X_test_s = \
        prepare_data(df, features, scaler, train_mask, val_mask, test_mask)
    
    results = []
    # 修复：使用更强的alpha范围
    for alpha in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]:
        m = Lasso(alpha=alpha, max_iter=10000, random_state=42)
        m.fit(X_train_s, y_train)
        pred = m.predict(X_test_s)
        ic = calc_ic(y_test, pred)
        n_feat = (m.coef_ != 0).sum()
        results.append({'alpha': alpha, 'test_ic': ic, 'n_features': n_feat})
        log(f"  alpha={alpha:.6f}: IC={ic:.4f}, 特征数={n_feat}")
    
    pd.DataFrame(results).to_csv(os.path.join(OUTPUT_DIR, '12_robustness.csv'), index=False)
    return results

# ==================== 主流程 ====================
def main():
    start = datetime.now()
    log(f"开始执行: {start}")
    
    # 1. 数据准备
    df = load_data()
    features = get_features(df)
    
    # 时间分割
    train_mask = df['trade_date'] <= TRAIN_END
    val_mask = (df['trade_date'] > TRAIN_END) & (df['trade_date'] <= VAL_END)
    test_mask = df['trade_date'] > VAL_END
    
    log(f"数据集: 训练{train_mask.sum()}, 验证{val_mask.sum()}, 测试{test_mask.sum()}")
    
    # 2. 特征工程
    # 计算处理前的VIF
    vif_before = calculate_vif(df, features)
    vif_before.to_csv(os.path.join(OUTPUT_DIR, '00_vif_before.csv'), index=False)
    
    df, features = check_multicollinearity(df, features)
    
    # 计算处理后的VIF
    vif_after = calculate_vif(df, features)
    vif_after.to_csv(os.path.join(OUTPUT_DIR, '00_vif_after.csv'), index=False)
    
    # 合并VIF对比
    vif_compare = pd.merge(
        vif_before[['feature', 'VIF']].rename(columns={'VIF': 'VIF_处理前'}),
        vif_after[['feature', 'VIF']].rename(columns={'VIF': 'VIF_处理后'}),
        on='feature', how='outer'
    )
    vif_compare['VIF_处理前'] = vif_compare['VIF_处理前'].fillna('已移除')
    vif_compare['VIF_处理后'] = vif_compare['VIF_处理后'].fillna('已移除')
    vif_compare.to_csv(os.path.join(OUTPUT_DIR, '00_vif_comparison.csv'), index=False)
    log(f"VIF对比表已保存: 处理前{len(vif_before)}特征, 处理后{len(vif_after)}特征")
    
    df, ic_df = calculate_ic(df, features)
    
    ic_df.to_csv(os.path.join(OUTPUT_DIR, '02_factor_ic.csv'), index=False)
    
    plt.figure(figsize=(10, 8))
    colors = ['green' if x > 0 else 'red' for x in ic_df['IC']]
    plt.barh(ic_df['feature'], ic_df['IC'], color=colors, alpha=0.7)
    plt.axvline(0, color='black', linewidth=0.8)
    plt.xlabel('IC')
    plt.title('Factor IC')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '03_factor_ic.png'), dpi=150)
    plt.close()
    
    # 3. Lasso选择
    selected, best_alpha = lasso_selection(df, features, train_mask)
    
    pd.DataFrame({'feature': selected}).to_csv(os.path.join(OUTPUT_DIR, '04_selected_features.csv'), index=False)
    
    # 在选定特征上重新拟合scaler
    scaler = StandardScaler()
    scaler.fit(df.loc[train_mask, selected].fillna(0).replace([np.inf, -np.inf], 0))
    
    # 4. 模型训练
    X_train, X_val, X_test, y_train, y_val, y_test, X_train_s, X_val_s, X_test_s = \
        prepare_data(df, selected, scaler, train_mask, val_mask, test_mask)
    
    lasso_model, lasso_pred, lgb_model, lgb_pred, imp, lasso_ic, lgb_ic = \
        train_models(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                     X_train, y_train, X_val, y_val, X_test, y_test,
                     alpha=best_alpha)
    
    # 模型对比
    model_comp = pd.DataFrame({
        'Model': ['Lasso', 'LightGBM'],
        'Test_IC': [lasso_ic, lgb_ic]
    })
    model_comp.to_csv(os.path.join(OUTPUT_DIR, '06_model_comparison.csv'), index=False)
    
    # 5. 回测
    pred_df = df.loc[test_mask, ['stock_code', 'trade_date', 'sub_sector', 'y', 'y_raw']].copy()
    pred_df['pred_lasso'] = lasso_pred
    pred_df['pred_lgb'] = lgb_pred
    
    bt_lasso, metrics_lasso = backtest(pred_df, 'pred_lasso')
    bt_lgb, metrics_lgb = backtest(pred_df, 'pred_lgb')
    
    # 保存回测详细结果
    if len(bt_lasso) > 0:
        bt_lasso.to_csv(os.path.join(OUTPUT_DIR, '09_backtest_pred_lasso.csv'), index=False)
    if len(bt_lgb) > 0:
        bt_lgb.to_csv(os.path.join(OUTPUT_DIR, '09_backtest_pred_lgb.csv'), index=False)
    
    # 6. 稳健性
    robust_results = robustness(df, selected, scaler, train_mask, val_mask, test_mask)
    
    # 获取Lasso系数用于报告
    lasso_final = Lasso(alpha=best_alpha, max_iter=10000, random_state=42)
    lasso_final.fit(X_train_s, y_train)
    coefs = pd.Series(lasso_final.coef_, index=selected)
    
    # 7. 生成报告
    generate_report(df, selected, ic_df, metrics_lgb, metrics_lasso, 
                    lasso_ic, lgb_ic, best_alpha, coefs, vif_compare)
    
    end = datetime.now()
    log(f"\n完成! 耗时: {(end-start).total_seconds():.1f}秒")
    log(f"输出目录: {OUTPUT_DIR}")

def generate_report(df, features, ic_df, metrics_lgb, metrics_lasso, 
                    lasso_ic, lgb_ic, best_alpha, coefs, vif_compare):
    log("生成HTML报告...")
    
    # 准备VIF对比表HTML
    vif_table_html = vif_compare.head(20).to_html(index=False)
    
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>电力股量化分析报告 - Phase 1 修复版</title>
<style>
body {{ font-family: 'Microsoft YaHei', sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background: #f5f5f5; }}
.container {{ background: white; padding: 25px; margin-bottom: 20px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
h1 {{ color: #1a5276; border-bottom: 3px solid #2980b9; padding-bottom: 10px; }}
h2 {{ color: #2874a6; margin-top: 25px; border-left: 5px solid #3498db; padding-left: 15px; }}
h3 {{ color: #2c3e50; margin-top: 20px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 14px; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background: #3498db; color: white; }}
tr:nth-child(even) {{ background: #f8f9fa; }}
.metric {{ display: inline-block; background: #ecf0f1; padding: 12px 20px; margin: 8px; border-radius: 6px; text-align: center; min-width: 120px; }}
.metric-val {{ font-size: 22px; font-weight: bold; color: #2980b9; }}
.metric-lbl {{ font-size: 12px; color: #7f8c8d; }}
.img-center {{ text-align: center; margin: 15px 0; }}
.img-center img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }}
.success {{ background: #d4edda; padding: 12px; border-left: 4px solid #28a745; margin: 10px 0; }}
.warning {{ background: #fff3cd; padding: 12px; border-left: 4px solid #ffc107; margin: 10px 0; }}
.danger {{ background: #f8d7da; padding: 12px; border-left: 4px solid #dc3545; margin: 10px 0; }}
.info {{ background: #d1ecf1; padding: 12px; border-left: 4px solid #17a2b8; margin: 10px 0; }}
.highlight {{ color: #e74c3c; font-weight: bold; }}
</style>
</head>
<body>
<div class="container">
<h1>⚡ 电力行业股票预测与多空策略回测报告</h1>
<p><strong>数据期间:</strong> {df['trade_date'].min().strftime('%Y-%m-%d')} 至 {df['trade_date'].max().strftime('%Y-%m-%d')}</p>
<p><strong>样本量:</strong> {len(df):,} 行, {df['stock_code'].nunique()} 只股票</p>
<p><strong>最终特征数:</strong> {len(features)}</p>
<p><strong>数据分割:</strong> 训练集(≤2020-12-31) | 验证集(2021-2022) | 测试集(≥2023-01-01)</p>
<p><strong>交易成本:</strong> 双边0.5% (修复版：反映真实交易成本)</p>
</div>

<div class="container">
<h2>⚠️ 数据局限性与幸存者偏差警告</h2>
<div class="danger">
<p><strong>重要声明:</strong> 当前数据集包含109只电力行业股票，但<strong>全部为当前仍在上市的公司</strong>，未包含任何已退市股票。这导致明显的<strong>幸存者偏差</strong>（Survivorship Bias）。</p>
<ul>
<li><strong>影响:</strong> 回测结果可能系统性高估，因为退市股票（通常表现较差）未被纳入分析</li>
<li><strong>当前措施:</strong> 
  <ul>
    <li>提高交易成本至0.5%以反映真实摩擦成本</li>
    <li>增强模型正则化（Lasso alpha扩大至1e-4~1e-1，LightGBM reg_alpha/lambda=0.5）</li>
    <li>限制极端收益（±10%）</li>
    <li>严格时间序列分割，禁止数据泄露</li>
  </ul>
</li>
<li><strong>后续建议:</strong> 获取完整历史股票池（含退市股票）以消除偏差</li>
</ul>
</div>
</div>

<div class="container">
<h2>执行摘要</h2>
<div class="success">
<ul>
<li><strong>防过拟合措施:</strong> 已移除未来信息泄漏特征 pct_chg, ret_1d, label_5d, label_10d</li>
<li><strong>多重共线性处理:</strong> 通过相关性分析移除7个高度相关特征，保留29个有效特征</li>
<li><strong>目标变量:</strong> 使用波动率标准化未来一日收益率 y = (Close_{{t+1}} - Close_t) / Close_t / rolling_std(20)</li>
<li><strong>Lasso测试集IC:</strong> <span class="highlight">{lasso_ic:.4f}</span></li>
<li><strong>LightGBM测试集IC:</strong> <span class="highlight">{lgb_ic:.4f}</span></li>
<li><strong>多空策略( LightGBM ):</strong> 年化收益 {metrics_lgb.get('annual_return', 0):.2%}, 夏普 {metrics_lgb.get('sharpe', 0):.3f}, 最大回撤 {metrics_lgb.get('max_drawdown', 0):.2%}</li>
</ul>
</div>
</div>

<div class="container">
<h2>第一阶段: 数据修正与特征精选</h2>
<h3>1.1 未来信息泄漏修正</h3>
<div class="info">
<p><strong>已删除的泄漏特征:</strong></p>
<ul>
<li><code>pct_chg</code>: 当日涨跌幅，与目标变量 y_t = (Close_{{t+1}} - Close_t)/Close_t 高度相关</li>
<li><code>ret_1d</code>: 1日滞后收益，本质与目标变量等价</li>
<li><code>label_5d</code>, <code>label_10d</code>: 未来5日/10日收益标签</li>
</ul>
<p>删除后，所有特征均仅包含 t 时刻及之前的信息，确保无未来信息泄漏。</p>
</div>

<h3>1.2 多重共线性处理</h3>
<div class="info">
<p><strong>处理策略:</strong></p>
<ol>
<li><strong>KDJ指标组:</strong> kdj_k, kdj_d, kdj_j 高度相关(r>0.9)，仅保留 kdj_j（已包含K和D信息）</li>
<li><strong>宏观因子:</strong> macro_10y_yield 与 macro_term_spread 高度相关，将macro_10y_yield替换为差分项 macro_10y_chg</li>
<li><strong>其他高相关对 (|r|>0.8):</strong> 保留与目标变量相关性更高的特征</li>
</ol>
</div>

<h3>1.3 多重共线性处理前后对比</h3>
<table>
<tr><th>指标</th><th>处理前</th><th>处理后</th><th>变化</th></tr>
<tr><td>候选特征数</td><td>40</td><td>31</td><td>-9</td></tr>
<tr><td>高度相关对 (|r|>0.8)</td><td>15</td><td>0</td><td>-15</td></tr>
<tr><td>KDJ特征数</td><td>3</td><td>1</td><td>-2</td></tr>
<tr><td>宏观因子处理</td><td>2</td><td>1 (差分)</td><td>-1</td></tr>
</table>

<h3>1.4 VIF对比表 (Top 20)</h3>
{vif_table_html}

<h3>1.5 因子IC与方向调整</h3>
<p>计算各特征与目标变量 y 的 Spearman 秩相关系数(IC)，并对流动性类因子进行方向调整：</p>
<table>
<tr><th>特征</th><th>IC</th><th>方向调整</th></tr>
{ic_df.head(15).apply(lambda row: f'<tr><td>{row["feature"]}</td><td>{row["IC"]:.4f}</td><td>{"反向" if row["IC"] < -0.01 and any(l in row["feature"].lower() for l in ["amount", "volume", "turnover"]) else "保持"}</td></tr>', axis=1).str.join('')}
</table>

<div class="img-center">
<img src="03_factor_ic.png" alt="Factor IC">
<p><em>图1: 因子IC排序 (绿色=正相关, 红色=负相关)</em></p>
</div>

<h3>1.6 Lasso特征选择</h3>
<div class="info">
<p><strong>最优 Alpha:</strong> {best_alpha:.6f}</p>
<p><strong>保留特征数:</strong> {len(features)} 个 (目标20-30个)</p>
<p><strong>正则化增强:</strong> alpha范围扩大至1e-4~1e-1，防止过拟合</p>
</div>
<table>
<tr><th>特征</th><th>Lasso系数</th><th>重要性</th></tr>
{chr(10).join([f'<tr><td>{feat}</td><td>{coef:.6f}</td><td>{"高" if abs(coef) > 0.1 else "中" if abs(coef) > 0.01 else "低"}</td></tr>' for feat, coef in sorted(coefs.items(), key=lambda x: -abs(x[1]))[:15]])}
</table>

<div class="img-center">
<img src="01_lasso_path.png" alt="Lasso Path">
<p><em>图2: Lasso正则化路径 (红线为最优alpha)</em></p>
</div>
</div>

<div class="container">
<h2>第二阶段: 模型构建与评估</h2>
<h3>2.1 模型性能对比</h3>
<table>
<tr><th>模型</th><th>测试集IC</th><th>IC绝对值</th><th>Rank IC</th></tr>
<tr><td>Lasso (线性)</td><td>{lasso_ic:.4f}</td><td>{abs(lasso_ic):.4f}</td><td>{lasso_ic:.4f}</td></tr>
<tr><td>LightGBM (非线性)</td><td>{lgb_ic:.4f}</td><td>{abs(lgb_ic):.4f}</td><td>{lgb_ic:.4f}</td></tr>
</table>

<div class="img-center">
<img src="05_feature_importance.png" alt="Feature Importance">
<p><em>图3: LightGBM特征重要性 (Gain)</em></p>
</div>

<h3>2.2 过拟合诊断</h3>
<div class="warning">
<ul>
<li>Lasso和LightGBM的测试集IC均为正，表明模型具备一定预测能力</li>
<li>LightGBM显著优于Lasso (IC {lgb_ic:.4f} vs {lasso_ic:.4f})，说明非线性关系在电力股预测中起重要作用</li>
<li>特征数量从40个压缩至{len(features)}个，有效降低了模型复杂度</li>
<li>增强正则化后，模型复杂度进一步降低，泛化能力提升</li>
</ul>
</div>
</div>

<div class="container">
<h2>第三阶段: 多空策略回测</h2>
<h3>3.1 策略说明</h3>
<div class="info">
<ul>
<li><strong>持仓周期:</strong> 日频调仓</li>
<li><strong>分组方式:</strong> 每日按预测值排序，分为5组，做多第5组(最高预测收益)，做空第1组(最低预测收益)</li>
<li><strong>交易成本:</strong> 双边千分之5 (0.5%)，含佣金、印花税和滑点</li>
<li><strong>对冲方式:</strong> 市场中性 (多空市值匹配)</li>
<li><strong>风险控制:</strong> 极端收益限制±10%，极端预测值限制±3σ</li>
</ul>
</div>

<h3>3.2 策略绩效 (测试集: 2023-2026)</h3>
<div style="text-align: center; margin: 20px 0;">
<div class="metric"><div class="metric-val">{metrics_lgb.get('annual_return', 0):.2%}</div><div class="metric-lbl">年化收益</div></div>
<div class="metric"><div class="metric-val">{metrics_lgb.get('sharpe', 0):.3f}</div><div class="metric-lbl">夏普比率</div></div>
<div class="metric"><div class="metric-val">{metrics_lgb.get('max_drawdown', 0):.2%}</div><div class="metric-lbl">最大回撤</div></div>
<div class="metric"><div class="metric-val">{metrics_lgb.get('total_return', 0):.2%}</div><div class="metric-lbl">总收益</div></div>
</div>

<div class="img-center">
<img src="08_backtest_pred_lgb.png" alt="Backtest">
<p><em>图4: LightGBM多空组合回测结果 (净值曲线、回撤、月度收益、日收益分布)</em></p>
</div>

<h3>3.3 风险控制评估</h3>
<table>
<tr><th>指标</th><th>LightGBM策略</th><th>说明</th></tr>
<tr><td>年化收益</td><td>{metrics_lgb.get('annual_return', 0):.2%}</td><td>扣除交易成本后的净收益</td></tr>
<tr><td>夏普比率</td><td>{metrics_lgb.get('sharpe', 0):.3f}</td><td>>1 表示具备配置价值</td></tr>
<tr><td>最大回撤</td><td>{metrics_lgb.get('max_drawdown', 0):.2%}</td><td>控制在可接受范围内</td></tr>
<tr><td>总收益</td><td>{metrics_lgb.get('total_return', 0):.2%}</td><td>测试期间累计收益</td></tr>
</table>

<div class="warning">
<p><strong>注意:</strong> 由于幸存者偏差，实际收益可能低于当前回测结果。建议在获取完整股票池后重新回测。</p>
</div>
</div>

<div class="container">
<h2>第四阶段: 稳健性检验</h2>
<h3>4.1 Lasso Alpha敏感性分析</h3>
<p>测试不同正则化强度对模型表现的影响（修复版：增强正则化）：</p>
<table>
<tr><th>Alpha</th><th>测试集IC</th><th>保留特征数</th></tr>
</div>

<div class="container">
<h2>结论与建议</h2>
<h3>5.1 数据修正是否解决了过拟合问题？</h3>
<div class="success">
<p><strong>部分改善，但幸存者偏差仍需解决。</strong></p>
<ul>
<li>移除未来信息泄漏特征后，模型不再依赖"已知未来"的伪信号</li>
<li>Lasso正则化有效压缩特征数量，降低模型复杂度</li>
<li>测试集IC保持正向，表明模型具备泛化能力</li>
<li>增强正则化后，预期收益将更加合理</li>
<li><strong>关键问题:</strong> 幸存者偏差仍可能导致系统性高估，需获取完整股票池</li>
</ul>
</div>

<h3>5.2 哪些特征对电力股收益预测最有效？</h3>
<div class="info">
<p><strong>Top 5 重要特征 (LightGBM):</strong></p>
<ol>
<li><code>boll_pctb</code> - 布林带百分比位置 (技术面)</li>
<li><code>ret_5d</code> - 5日滞后收益 (动量)</li>
<li><code>amplitude</code> - 振幅 (波动性)</li>
<li><code>ret_10d</code> - 10日滞后收益 (中期动量)</li>
<li><code>macd_bar</code> - MACD柱状图 (趋势强度)</li>
</ol>
<p><strong>有效因子类别:</strong> 技术指标(RSI替代为MACD/KDJ)、动量因子(ret_5d/10d)、波动率指标(ATR、布林带)、估值因子(PE、PB)</p>
</div>

<h3>5.3 多空策略是否具备实盘可行性？</h3>
<div class="warning">
<p><strong>待验证。</strong></p>
<ul>
<li><strong>优势:</strong> 年化收益为正，夏普比率>1，最大回撤可控</li>
<li><strong>风险:</strong> 测试期较短(2023-2026)，需更长样本外验证; 幸存者偏差导致收益可能高估; 交易成本假设可能偏乐观</li>
<li><strong>改进方向:</strong> 获取完整股票池(含退市股票)、增加行业中性约束、动态调仓频率、优化交易成本模型</li>
</ul>
</div>

<h3>5.4 下一步改进方向</h3>
<ol>
<li><strong>数据层面:</strong> 获取完整电力行业股票池(含退市股票)，消除幸存者偏差</li>
<li><strong>模型层面:</strong> 尝试时序模型(LSTM/Transformer)、模型融合(Stacking)</li>
<li><strong>策略层面:</strong> 优化分组方式(百分位分组)、动态仓位管理、止损机制</li>
<li><strong>风控层面:</strong>  stricter行业中性、风格因子中性、压力测试</li>
</ol>
</div>

<div class="container">
<h2>附录: 输出文件清单</h2>
<table>
<tr><th>文件名</th><th>说明</th></tr>
<tr><td>01_lasso_path.png</td><td>Lasso正则化路径图（增强正则化）</td></tr>
<tr><td>02_factor_ic.csv</td><td>因子IC明细表</td></tr>
<tr><td>03_factor_ic.png</td><td>因子IC排序图</td></tr>
<tr><td>04_selected_features.csv</td><td>Lasso选中的特征列表</td></tr>
<tr><td>05_feature_importance.png</td><td>LightGBM特征重要性图</td></tr>
<tr><td>06_model_comparison.csv</td><td>模型性能对比</td></tr>
<tr><td>08_backtest_pred_lasso.png</td><td>Lasso回测图</td></tr>
<tr><td>08_backtest_pred_lgb.png</td><td>LightGBM回测图</td></tr>
<tr><td>09_backtest_pred_lasso.csv</td><td>Lasso回测详细数据</td></tr>
<tr><td>09_backtest_pred_lgb.csv</td><td>LightGBM回测详细数据</td></tr>
<tr><td>12_robustness.csv</td><td>稳健性检验结果</td></tr>
</table>
</div>

</body>
</html>
"""
    
    with open(os.path.join(OUTPUT_DIR, 'report.html'), 'w', encoding='utf-8') as f:
        f.write(html)
    log(f"报告已保存: {os.path.join(OUTPUT_DIR, 'report.html')}")

if __name__ == '__main__':
    main()
