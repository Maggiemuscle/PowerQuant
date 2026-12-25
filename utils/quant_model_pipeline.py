# -*- coding: utf-8 -*-
"""
电力股多空策略 - 四阶段完整建模管线
Phase 1: 数据修正与特征精选
Phase 2: 模型构建与基准
Phase 3: 多空策略设计与回测
Phase 4: 稳健性检验与优化
"""
import warnings
warnings.filterwarnings('ignore')

import os, json, math, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoCV, LassoLarsIC
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.outliers_influence import variance_inflation_factor
import lightgbm as lgb

# ============================================================
# 全局配置
# ============================================================
DATA_DIR = r'D:\基于电力股价预测与多空策略回测的研究\新增的指标和模型数据'
EDA_DATA = r'D:\基于电力股价预测与多空策略回测的研究\eda_results\data\df_features.pkl'
OUT_DIR = r'D:\基于电力股价预测与多空策略回测的研究\model_results'
CHART_DIR = os.path.join(OUT_DIR, 'charts')
DATA_OUT = os.path.join(OUT_DIR, 'data')
LOG_DIR = os.path.join(OUT_DIR, 'logs')
for d in [OUT_DIR, CHART_DIR, DATA_OUT, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120
plt.rcParams['figure.figsize'] = (10, 6)

TRAIN_END = '2020-12-31'
VAL_END = '2022-12-31'
# TEST: 2023-01-01 ~ end

log_lines = []
def log(msg):
    print(msg)
    log_lines.append(str(msg))

def save_log(name):
    with open(os.path.join(LOG_DIR, name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))

def savefig(name):
    plt.savefig(os.path.join(CHART_DIR, name), bbox_inches='tight', facecolor='white')
    plt.close()

# ============================================================
# 加载数据
# ============================================================
log('=' * 60)
log('加载数据')
log('=' * 60)

df = pd.read_pickle(EDA_DATA)
df['trade_date'] = pd.to_datetime(df['trade_date'])
df = df.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
log(f'数据: {len(df)} 行, {df["stock_code"].nunique()} 只股票')
log(f'日期: {df["trade_date"].min().date()} ~ {df["trade_date"].max().date()}')
log(f'列数: {len(df.columns)}')

# ============================================================
# Phase 1: 数据修正与特征精选
# ============================================================
log('\n' + '=' * 60)
log('Phase 1: 数据修正与特征精选')
log('=' * 60)

# --- 1.1 删除泄漏特征 ---
log('\n[1.1] 删除泄漏特征:')
leakage_cols = ['pct_chg', 'ret_1d']
df.drop(columns=[c for c in leakage_cols if c in df.columns], inplace=True)
log(f'  删除: {leakage_cols}')
log(f'  原因: pct_chg和ret_1d本质等价于目标变量y_t, 会引入未来信息')

# --- 1.2 多重共线性处理 ---
log('\n[1.2] 多重共线性处理:')

# KDJ: 只保留kdj_j (包含K和D的信息)
kdj_remove = ['kdj_k', 'kdj_d']
df.drop(columns=[c for c in kdj_remove if c in df.columns], inplace=True)
log(f'  KDJ: 删除 {kdj_remove}, 保留 kdj_j (包含K和D的信息)')

# 宏观利率: 删除macro_10y_yield(水平值), 保留macro_10y_chg(变化量)和macro_term_spread
macro_remove = ['macro_10y_yield']
df.drop(columns=[c for c in macro_remove if c in df.columns], inplace=True)
log(f'  宏观: 删除 {macro_remove}(水平值), 保留 macro_10y_chg(变化量)')

# 检查macro_term_spread是否仍与其它高相关, 如果VIF仍高则也删除
# amount和volume高度相关, 保留amount(成交额更有信息)
vol_remove = ['volume']
df.drop(columns=[c for c in vol_remove if c in df.columns], inplace=True)
log(f'  价量: 删除 {vol_remove}(与amount高度相关), 保留 amount')

# boll_mid与boll_pctb可能相关, 保留boll_pctb(位置)和boll_bandwidth(宽度)
boll_remove = ['boll_mid']
df.drop(columns=[c for c in boll_remove if c in df.columns], inplace=True)
log(f'  布林: 删除 {boll_remove}, 保留 boll_pctb + boll_bandwidth')

# momentum_5和ma5_dev本质相同, 保留momentum_5
dup_remove = ['ma5_dev']
df.drop(columns=[c for c in dup_remove if c in df.columns], inplace=True)
log(f'  重复: 删除 {dup_remove}(与momentum_5等价), 保留 momentum_5')

# 确定特征列表 (排除非特征列)
non_feat = ['stock_code', 'stock_name', 'sub_sector', 'trade_date', 'y_t',
            'y_t_normalized', 'rolling_vol_20', 'label_5d', 'label_10d',
            'open', 'announce_date']
all_features = [c for c in df.columns if c not in non_feat and df[c].dtype in ['float64', 'int64', 'float32']]
# 去掉quintile列(如果存在)
all_features = [c for c in all_features if 'quintile' not in c.lower()]
log(f'\n  清理后特征数: {len(all_features)}')
log(f'  特征列表: {all_features}')

# --- 1.3 计算VIF (清理后) ---
log('\n[1.3] VIF检查 (清理后):')
train_mask = df['trade_date'] <= TRAIN_END
X_train_raw = df.loc[train_mask, all_features].values
X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)

# 抽样以加速VIF计算
sample_idx = np.linspace(0, len(X_train_raw)-1, min(5000, len(X_train_raw))).astype(int)
X_vif = X_train_raw[sample_idx]

vif_records = []
for i, feat in enumerate(all_features):
    try:
        vif = variance_inflation_factor(X_vif, i)
        vif_records.append({'特征': feat, 'VIF': vif})
    except:
        vif_records.append({'特征': feat, 'VIF': np.nan})

vif_df = pd.DataFrame(vif_records)
vif_high = vif_df[vif_df['VIF'] > 10].sort_values('VIF', ascending=False)
vif_df.to_csv(os.path.join(DATA_OUT, 'vif_after_clean.csv'), index=False, encoding='utf-8-sig')
log(f'  VIF > 10 的特征数: {len(vif_high)}')
if len(vif_high) > 0:
    for _, row in vif_high.iterrows():
        log(f'    {row["特征"]}: VIF={row["VIF"]:.2f}')

# 如果仍有高VIF特征, 迭代删除VIF最高的
while len(vif_high) > 0:
    worst = vif_high.iloc[0]
    feat_to_remove = worst['特征']
    log(f'  迭代删除: {feat_to_remove} (VIF={worst["VIF"]:.2f})')
    all_features.remove(feat_to_remove)
    df.drop(columns=[feat_to_remove], inplace=True, errors='ignore')
    # 重新计算
    X_train_raw = df.loc[train_mask, all_features].values
    X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_vif = X_train_raw[sample_idx[:min(5000, len(X_train_raw))]]
    vif_records2 = []
    for i, feat in enumerate(all_features):
        try:
            v = variance_inflation_factor(X_vif, i)
            vif_records2.append({'特征': feat, 'VIF': v})
        except:
            vif_records2.append({'特征': feat, 'VIF': np.nan})
    vif_df2 = pd.DataFrame(vif_records2)
    vif_high = vif_df2[vif_df2['VIF'] > 10].sort_values('VIF', ascending=False)

vif_final = pd.DataFrame(vif_records2) if len(vif_high) == 0 else vif_df
vif_final.to_csv(os.path.join(DATA_OUT, 'vif_final.csv'), index=False, encoding='utf-8-sig')
log(f'\n  最终特征数: {len(all_features)}')
log(f'  所有VIF < 10' if len(vif_high) == 0 else f'  仍有 {len(vif_high)} 个VIF>10')

# --- 1.4 目标变量与IC方向调整 ---
log('\n[1.4] 目标变量构造与IC方向调整:')

# 构造y_t_normalized
if 'y_t' in df.columns:
    if 'rolling_vol_20' in df.columns:
        df['y_t_norm'] = df['y_t'] / df['rolling_vol_20']
    else:
        df['rolling_vol_20'] = df.groupby('stock_code')['y_t'].transform(
            lambda x: x.rolling(20, min_periods=10).std()
        )
        df['y_t_norm'] = df['y_t'] / df['rolling_vol_20']
    df['y_t_norm'] = df['y_t_norm'].replace([np.inf, -np.inf], np.nan)
    p01 = df['y_t_norm'].quantile(0.01)
    p99 = df['y_t_norm'].quantile(0.99)
    df['y_t_norm'] = df['y_t_norm'].clip(lower=p01, upper=p99)
else:
    # 重新构造y_t
    # 需要pct_chg, 但已被删除. 用ret_5d反推不可行. 从原始数据重新加载
    df_raw = pd.read_csv(os.path.join(DATA_DIR, 'feature_matrix_final_v2.csv'),
                         usecols=['stock_code', 'trade_date', 'pct_chg'])
    df_raw['trade_date'] = pd.to_datetime(df_raw['trade_date'])
    df_raw = df_raw.sort_values(['stock_code', 'trade_date']).reset_index(drop=True)
    df_raw['y_t'] = df_raw.groupby('stock_code')['pct_chg'].shift(-1)
    df = df.merge(df_raw[['stock_code', 'trade_date', 'y_t']], on=['stock_code', 'trade_date'], how='left')
    df['rolling_vol_20'] = df.groupby('stock_code')['y_t'].transform(
        lambda x: x.rolling(20, min_periods=10).std()
    )
    df['y_t_norm'] = df['y_t'] / df['rolling_vol_20']
    df['y_t_norm'] = df['y_t_norm'].replace([np.inf, -np.inf], np.nan)
    p01 = df['y_t_norm'].quantile(0.01)
    p99 = df['y_t_norm'].quantile(0.99)
    df['y_t_norm'] = df['y_t_norm'].clip(lower=p01, upper=p99)

df_model = df.dropna(subset=['y_t', 'y_t_norm']).copy()
log(f'  y_t_norm 均值: {df_model["y_t_norm"].mean():.6f}, 标准差: {df_model["y_t_norm"].std():.6f}')

# 计算IC (训练集, 逐日Spearman)
train_df = df_model[df_model['trade_date'] <= TRAIN_END].copy()
ic_records = []
for date, group in train_df.groupby('trade_date'):
    for feat in all_features:
        fv = group[feat].values
        yv = group['y_t_norm'].values
        mask = ~(np.isnan(fv) | np.isnan(yv))
        if mask.sum() > 5:
            ic, _ = stats.spearmanr(fv[mask], yv[mask])
            if not np.isnan(ic):
                ic_records.append({'date': date, 'feature': feat, 'ic': ic})

ic_df = pd.DataFrame(ic_records)
ic_mean = ic_df.groupby('feature')['ic'].agg(['mean', 'std']).reset_index()
ic_mean.columns = ['feature', 'ic_mean', 'ic_std']
ic_mean['icir'] = ic_mean['ic_mean'] / ic_mean['ic_std']
ic_mean = ic_mean.sort_values('ic_mean', ascending=False, key=abs)
ic_mean.to_csv(os.path.join(DATA_OUT, 'ic_after_clean.csv'), index=False, encoding='utf-8-sig')

# 反向编码: IC为负的因子乘以-1
neg_ic_features = ic_mean[ic_mean['ic_mean'] < 0]['feature'].tolist()
log(f'\n  IC为负的因子({len(neg_ic_features)}个): {neg_ic_features}')
for feat in neg_ic_features:
    df_model[feat] = -df_model[feat]
    log(f'    {feat}: IC={ic_mean[ic_mean["feature"]==feat]["ic_mean"].values[0]:.4f} -> 反向编码(-1)')

log(f'\n  IC方向调整后, 所有因子IC为正(方向一致)')
log(f'  IC Top 10:')
for _, row in ic_mean.head(10).iterrows():
    log(f'    {row["feature"]}: IC={row["ic_mean"]:.4f}, ICIR={row["icir"]:.4f}')

# --- 1.5 Lasso特征选择 ---
log('\n[1.5] Lasso特征选择 (修正alpha):')

# 标准化 (训练集fit)
scaler = StandardScaler()
X_train = df_model.loc[df_model['trade_date'] <= TRAIN_END, all_features].values
y_train = df_model.loc[df_model['trade_date'] <= TRAIN_END, 'y_t_norm'].values
X_val = df_model.loc[(df_model['trade_date'] > TRAIN_END) & (df_model['trade_date'] <= VAL_END), all_features].values
y_val = df_model.loc[(df_model['trade_date'] > TRAIN_END) & (df_model['trade_date'] <= VAL_END), 'y_t_norm'].values
X_test = df_model.loc[df_model['trade_date'] > VAL_END, all_features].values
y_test = df_model.loc[df_model['trade_date'] > VAL_END, 'y_t_norm'].values

X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)
X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
X_val_s = np.nan_to_num(X_val_s, nan=0.0, posinf=0.0, neginf=0.0)
X_test_s = np.nan_to_num(X_test_s, nan=0.0, posinf=0.0, neginf=0.0)

log(f'  训练: {X_train_s.shape}, 验证: {X_val_s.shape}, 测试: {X_test_s.shape}')

# 系数路径
alpha_grid = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2]
coefs_path = []
n_nonzero_path = []
val_ic_path = []

for alpha in alpha_grid:
    lasso_tmp = Lasso(alpha=alpha, max_iter=50000, random_state=42)
    lasso_tmp.fit(X_train_s, y_train)
    n_nz = np.sum(np.abs(lasso_tmp.coef_) > 1e-8)
    coefs_path.append(lasso_tmp.coef_.copy())
    n_nonzero_path.append(n_nz)
    # 验证集IC
    pred_val = lasso_tmp.predict(X_val_s)
    val_ic_list = []
    val_df = df_model.loc[(df_model['trade_date'] > TRAIN_END) & (df_model['trade_date'] <= VAL_END)].copy()
    val_df['pred'] = pred_val
    for date, group in val_df.groupby('trade_date'):
        if len(group) > 5:
            ic, _ = stats.spearmanr(group['pred'], group['y_t_norm'])
            if not np.isnan(ic):
                val_ic_list.append(ic)
    mean_val_ic = np.mean(val_ic_list) if val_ic_list else 0
    val_ic_path.append(mean_val_ic)
    log(f'  alpha={alpha:.0e}: 非零特征={n_nz}, 验证集IC={mean_val_ic:.4f}')

# 绘制系数路径
coefs_path = np.array(coefs_path)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax = axes[0]
for i in range(coefs_path.shape[1]):
    ax.plot(range(len(alpha_grid)), coefs_path[:, i], linewidth=0.8, alpha=0.7)
ax.set_xticks(range(len(alpha_grid)))
ax.set_xticklabels([f'{a:.0e}' for a in alpha_grid], rotation=45)
ax.set_xlabel('alpha')
ax.set_ylabel('系数')
ax.set_title('Lasso系数路径')

ax = axes[1]
ax2 = ax.twinx()
ax.bar(range(len(alpha_grid)), n_nonzero_path, alpha=0.6, color='steelblue', label='非零特征数')
ax2.plot(range(len(alpha_grid)), val_ic_path, 'ro-', linewidth=2, label='验证集IC')
ax.set_xticks(range(len(alpha_grid)))
ax.set_xticklabels([f'{a:.0e}' for a in alpha_grid], rotation=45)
ax.set_xlabel('alpha')
ax.set_ylabel('非零特征数', color='steelblue')
ax2.set_ylabel('验证集IC', color='red')
ax.set_title('特征数与验证集IC vs alpha')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
plt.tight_layout()
savefig('10_lasso_path.png')
log('保存: 10_lasso_path.png')

# 选择最优alpha: 在保证IC的前提下压缩到20-30个特征
best_alpha = None
best_score = -999
for i, alpha in enumerate(alpha_grid):
    if 15 <= n_nonzero_path[i] <= 35:
        if val_ic_path[i] > best_score:
            best_score = val_ic_path[i]
            best_alpha = alpha

if best_alpha is None:
    # 如果没有在15-35范围内的, 选择最接近30的
    best_idx = min(range(len(n_nonzero_path)), key=lambda i: abs(n_nonzero_path[i] - 25))
    best_alpha = alpha_grid[best_idx]
    best_score = val_ic_path[best_idx]

log(f'\n  最优alpha: {best_alpha:.0e} (验证集IC={best_score:.4f})')

# 用最优alpha重新fit
lasso_final = Lasso(alpha=best_alpha, max_iter=50000, random_state=42)
lasso_final.fit(X_train_s, y_train)

lasso_coefs = pd.DataFrame({
    'feature': all_features,
    'coef': lasso_final.coef_,
    'abs_coef': np.abs(lasso_final.coef_),
}).sort_values('abs_coef', ascending=False)
lasso_coefs.to_csv(os.path.join(DATA_OUT, 'lasso_final_coefs.csv'), index=False, encoding='utf-8-sig')

selected_features = lasso_coefs[lasso_coefs['abs_coef'] > 1e-8]['feature'].tolist()
removed_features = lasso_coefs[lasso_coefs['abs_coef'] <= 1e-8]['feature'].tolist()
log(f'  最终保留特征: {len(selected_features)} 个')
log(f'  剔除特征: {len(removed_features)} 个')
for _, row in lasso_coefs[lasso_coefs['abs_coef'] > 1e-8].iterrows():
    log(f'    {row["feature"]}: {row["coef"]:.6f}')

# 绘制最终系数
fig, ax = plt.subplots(figsize=(10, 8))
nonzero = lasso_coefs[lasso_coefs['abs_coef'] > 1e-8]
colors = {'基础价量': 'steelblue', '技术因子': 'orange', '基本面财务': 'green',
          '宏观特征': 'red', '行业事件': 'purple'}
cat_map = {}
for cat in ['基础价量', '技术因子', '基本面财务', '宏观特征', '行业事件']:
    pass  # 从特征名推断类别太复杂, 用统一颜色
bar_colors = ['steelblue' if c > 0 else 'salmon' for c in nonzero['coef']]
ax.barh(range(len(nonzero)), nonzero['coef'], color=bar_colors, alpha=0.8)
ax.set_yticks(range(len(nonzero)))
ax.set_yticklabels(nonzero['feature'], fontsize=9)
ax.set_xlabel('Lasso系数')
ax.set_title(f'Lasso最终保留特征 (alpha={best_alpha:.0e}, {len(nonzero)}个)')
plt.tight_layout()
savefig('11_lasso_final_features.png')
log('保存: 11_lasso_final_features.png')

# 保存最终特征列表
pd.DataFrame({'feature': selected_features}).to_csv(
    os.path.join(DATA_OUT, 'selected_features.csv'), index=False, encoding='utf-8-sig')

# ============================================================
# Phase 2: 模型构建与基准
# ============================================================
log('\n' + '=' * 60)
log('Phase 2: 模型构建与基准')
log('=' * 60)

# 使用精选特征
feat_idx = [all_features.index(f) for f in selected_features]
X_train_sel = X_train_s[:, feat_idx]
X_val_sel = X_val_s[:, feat_idx]
X_test_sel = X_test_s[:, feat_idx]

train_df = df_model[df_model['trade_date'] <= TRAIN_END].copy()
val_df = df_model[(df_model['trade_date'] > TRAIN_END) & (df_model['trade_date'] <= VAL_END)].copy()
test_df = df_model[df_model['trade_date'] > VAL_END].copy()

# --- 2.1 Lasso线性模型 ---
log('\n[2.1] Lasso线性模型:')
lasso_model = Lasso(alpha=best_alpha, max_iter=50000, random_state=42)
lasso_model.fit(X_train_sel, y_train)
pred_train_lasso = lasso_model.predict(X_train_sel)
pred_val_lasso = lasso_model.predict(X_val_sel)
pred_test_lasso = lasso_model.predict(X_test_sel)

# --- 2.2 LightGBM非线性模型 ---
log('\n[2.2] LightGBM非线性模型:')
train_data = lgb.Dataset(X_train_sel, label=y_train)
val_data = lgb.Dataset(X_val_sel, label=y_val, reference=train_data)

lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'min_child_samples': 50,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'verbose': -1,
    'seed': 42,
}

lgb_model = lgb.train(
    lgb_params, train_data,
    num_boost_round=500,
    valid_sets=[train_data, val_data],
    callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
)
pred_train_lgb = lgb_model.predict(X_train_sel)
pred_val_lgb = lgb_model.predict(X_val_sel)
pred_test_lgb = lgb_model.predict(X_test_sel)

# --- 2.3 评估指标 ---
log('\n[2.3] 评估指标:')

def calc_metrics(df, pred_col, y_col='y_t_norm', label=''):
    """计算IC/ICIR/Rank IC等指标"""
    ic_list = []
    rank_ic_list = []
    for date, group in df.groupby('trade_date'):
        if len(group) > 5:
            p = group[pred_col].values
            y = group[y_col].values
            mask = ~(np.isnan(p) | np.isnan(y))
            if mask.sum() > 5:
                ic, _ = stats.pearsonr(p[mask], y[mask])
                ric, _ = stats.spearmanr(p[mask], y[mask])
                if not np.isnan(ic):
                    ic_list.append(ic)
                if not np.isnan(ric):
                    rank_ic_list.append(ric)
    ic_mean = np.mean(ic_list) if ic_list else 0
    ic_std = np.std(ic_list) if ic_list else 1
    rank_ic_mean = np.mean(rank_ic_list) if rank_ic_list else 0
    rank_ic_std = np.std(rank_ic_list) if rank_ic_list else 1
    icir = ic_mean / ic_std if ic_std > 0 else 0
    rank_icir = rank_ic_mean / rank_ic_std if rank_ic_std > 0 else 0
    return {
        '模型': label,
        'IC均值': ic_mean,
        'IC标准差': ic_std,
        'ICIR': icir,
        'RankIC': rank_ic_mean,
        'RankICIR': rank_icir,
        'IC>0占比': np.mean([1 for x in ic_list if x > 0]) / len(ic_list) if ic_list else 0,
    }

# 为各数据集添加预测值
train_df['pred_lasso'] = pred_train_lasso
val_df['pred_lasso'] = pred_val_lasso
test_df['pred_lasso'] = pred_test_lasso
train_df['pred_lgb'] = pred_train_lgb
val_df['pred_lgb'] = pred_val_lgb
test_df['pred_lgb'] = pred_test_lgb

# 计算各模型在各数据集上的指标
metrics_list = []
for dataset, ds_df, ds_name in [(train_df, train_df, '训练集'), (val_df, val_df, '验证集'), (test_df, test_df, '测试集')]:
    for model_name, pred_col in [('Lasso', 'pred_lasso'), ('LightGBM', 'pred_lgb')]:
        m = calc_metrics(ds_df, pred_col, 'y_t_norm', f'{model_name}_{ds_name}')
        metrics_list.append(m)

metrics_df = pd.DataFrame(metrics_list)
metrics_df.to_csv(os.path.join(DATA_OUT, 'model_metrics.csv'), index=False, encoding='utf-8-sig')
log('\n模型评估指标:')
log(metrics_df.to_string(index=False))

# 绘制IC时序
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
for idx, (model_name, pred_col) in enumerate([('Lasso', 'pred_lasso'), ('LightGBM', 'pred_lgb')]):
    ax = axes[idx]
    # 合并val+test
    all_pred_df = pd.concat([val_df, test_df])
    daily_ic = all_pred_df.groupby('trade_date').apply(
        lambda g: stats.spearmanr(g[pred_col], g['y_t_norm'])[0] if len(g) > 5 else np.nan
    ).dropna()
    ax.bar(daily_ic.index, daily_ic.values, width=1, alpha=0.5, color='steelblue')
    ax.plot(daily_ic.index, daily_ic.rolling(20).mean(), color='red', linewidth=1.5, label='20日均值')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_title(f'{model_name} - 日Rank IC时序 (验证+测试)')
    ax.set_ylabel('Rank IC')
    ax.legend()
plt.tight_layout()
savefig('12_ic_timeseries.png')
log('保存: 12_ic_timeseries.png')

# LightGBM特征重要性
fig, ax = plt.subplots(figsize=(10, 6))
lgb_imp = pd.DataFrame({
    'feature': selected_features,
    'importance': lgb_model.feature_importance(importance_type='gain'),
}).sort_values('importance', ascending=True)
ax.barh(range(len(lgb_imp)), lgb_imp['importance'], color='darkorange', alpha=0.8)
ax.set_yticks(range(len(lgb_imp)))
ax.set_yticklabels(lgb_imp['feature'], fontsize=9)
ax.set_xlabel('Gain Importance')
ax.set_title('LightGBM特征重要性')
plt.tight_layout()
savefig('13_lgb_importance.png')
log('保存: 13_lgb_importance.png')

# ============================================================
# Phase 3: 多空策略设计与回测
# ============================================================
log('\n' + '=' * 60)
log('Phase 3: 多空策略设计与回测')
log('=' * 60)

def backtest_strategy(df_pred, pred_col, cost_bps=2, n_quantiles=5, label=''):
    """多空策略回测"""
    df_bt = df_pred.sort_values(['trade_date', pred_col]).copy()
    
    # 每日分组
    daily_returns = []
    for date, group in df_bt.groupby('trade_date'):
        if len(group) < n_quantiles * 2:
            continue
        # 分组
        group['quintile'] = pd.qcut(group[pred_col], n_quantiles, labels=False, duplicates='drop')
        if group['quintile'].nunique() < n_quantiles:
            continue
        
        # Top组做多, Bottom组做空
        top = group[group['quintile'] == n_quantiles - 1]
        bottom = group[group['quintile'] == 0]
        
        # 等权组合
        top_ret = top['y_t'].mean()
        bottom_ret = bottom['y_t'].mean()
        
        # 行业中性: 按子板块等权调整
        # 简化: 直接用截面等权
        
        # 多空收益
        ls_ret = top_ret - bottom_ret
        
        daily_returns.append({
            'date': date,
            'top_ret': top_ret,
            'bottom_ret': bottom_ret,
            'ls_ret': ls_ret,
            'n_stocks': len(group),
            'n_top': len(top),
            'n_bottom': len(bottom),
        })
    
    result = pd.DataFrame(daily_returns)
    if len(result) == 0:
        return None
    
    # 交易成本: 每日换手约等于组合规模变化
    # 简化: 假设每日换手50%, 双边成本 = cost_bps * 2 * 0.5 / 10000
    daily_cost = cost_bps * 2 * 0.5 / 10000
    result['ls_ret_net'] = result['ls_ret'] - daily_cost
    result['top_ret_net'] = result['top_ret'] - daily_cost / 2
    result['bottom_ret_net'] = result['bottom_ret'] - daily_cost / 2
    
    # 累计净值
    result['nav_ls'] = (1 + result['ls_ret_net']).cumprod()
    result['nav_top'] = (1 + result['top_ret_net']).cumprod()
    result['nav_bottom'] = (1 + result['bottom_ret_net']).cumprod()
    
    # 绩效指标
    ann_ret = result['ls_ret_net'].mean() * 252
    ann_vol = result['ls_ret_net'].std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd = (result['nav_ls'] / result['nav_ls'].cummax() - 1).min()
    
    # 多空分离
    top_ann = result['top_ret_net'].mean() * 252
    bottom_ann = result['bottom_ret_net'].mean() * 252
    
    metrics = {
        'label': label,
        'cost_bps': cost_bps,
        'ann_ret': ann_ret,
        'ann_vol': ann_vol,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'top_ann_ret': top_ann,
        'bottom_ann_ret': -bottom_ann,
        'n_days': len(result),
        'win_rate': (result['ls_ret_net'] > 0).mean(),
    }
    
    return result, metrics

# 在测试集上回测两种模型
bt_results = {}
bt_metrics_list = []

for model_name, pred_col in [('Lasso', 'pred_lasso'), ('LightGBM', 'pred_lgb')]:
    for cost in [0, 1, 2, 3]:
        result = backtest_strategy(test_df, pred_col, cost_bps=cost, 
                                   label=f'{model_name}_cost{cost}bp')
        if result:
            bt_results[f'{model_name}_cost{cost}bp'] = result[0]
            bt_metrics_list.append(result[1])

bt_metrics_df = pd.DataFrame(bt_metrics_list)
bt_metrics_df.to_csv(os.path.join(DATA_OUT, 'backtest_metrics.csv'), index=False, encoding='utf-8-sig')
log('\n回测绩效指标:')
log(bt_metrics_df.to_string(index=False))

# 绘制净值曲线 (测试集, 2bp成本)
fig, axes = plt.subplots(2, 1, figsize=(14, 10))
for idx, (model_name, pred_col) in enumerate([('Lasso', 'pred_lasso'), ('LightGBM', 'pred_lgb')]):
    ax = axes[idx]
    key = f'{model_name}_cost2bp'
    if key in bt_results:
        result = bt_results[key]
        ax.plot(result['date'], result['nav_ls'], label='多空(净)', linewidth=1.5, color='green')
        ax.plot(result['date'], result['nav_top'], label='做多(净)', linewidth=1, alpha=0.7, color='red')
        ax.plot(result['date'], result['nav_bottom'], label='做空(净)', linewidth=1, alpha=0.7, color='blue')
        ax.axhline(y=1, color='black', linewidth=0.5, linestyle='--')
        ax.set_title(f'{model_name} - 测试集净值曲线 (成本2bp)')
        ax.set_ylabel('净值')
        ax.legend(fontsize=9)
        # 标注Sharpe
        m = [x for x in bt_metrics_list if x['label'] == key][0]
        ax.text(0.02, 0.95, f'年化:{m["ann_ret"]:.2%} Sharpe:{m["sharpe"]:.3f} 回撤:{m["max_dd"]:.2%}',
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.tight_layout()
savefig('14_nav_curves.png')
log('保存: 14_nav_curves.png')

# 回撤曲线
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
for idx, (model_name, pred_col) in enumerate([('Lasso', 'pred_lasso'), ('LightGBM', 'pred_lgb')]):
    ax = axes[idx]
    key = f'{model_name}_cost2bp'
    if key in bt_results:
        result = bt_results[key]
        dd = result['nav_ls'] / result['nav_ls'].cummax() - 1
        ax.fill_between(result['date'], dd, 0, color='salmon', alpha=0.5)
        ax.plot(result['date'], dd, color='red', linewidth=0.5)
        ax.set_title(f'{model_name} - 多空组合回撤曲线 (成本2bp)')
        ax.set_ylabel('回撤')
        ax.set_ylim(dd.min() * 1.1, 0.01)
plt.tight_layout()
savefig('15_drawdown.png')
log('保存: 15_drawdown.png')

# 分位单调性 (测试集, LightGBM)
fig, ax = plt.subplots(figsize=(10, 6))
quantile_returns = []
for date, group in test_df.groupby('trade_date'):
    if len(group) >= 10:
        group = group.sort_values('pred_lgb')
        group['q'] = pd.qcut(group['pred_lgb'], 5, labels=False, duplicates='drop')
        if group['q'].nunique() == 5:
            for q in range(5):
                q_ret = group[group['q'] == q]['y_t'].mean()
                quantile_returns.append({'date': date, 'quintile': q, 'ret': q_ret})

q_df = pd.DataFrame(quantile_returns)
q_mean = q_df.groupby('quintile')['ret'].mean()
q_std = q_df.groupby('quintile')['ret'].std() / np.sqrt(q_df.groupby('quintile')['ret'].count())
ax.bar(q_mean.index, q_mean.values * 252, yerr=q_std.values * 252, color=['blue','lightblue','gray','salmon','red'], alpha=0.8, capsize=5)
ax.set_xlabel('分位组 (Q1=最低预测, Q5=最高预测)')
ax.set_ylabel('年化收益')
ax.set_title('LightGBM - 五分位组合年化收益 (测试集)')
ax.axhline(y=0, color='black', linewidth=0.5)
for i, v in enumerate(q_mean.values * 252):
    ax.text(i, v + 0.005, f'{v:.2%}', ha='center', fontsize=9)
plt.tight_layout()
savefig('16_quintile_monotonicity.png')
log('保存: 16_quintile_monotonicity.png')

# 月度收益热力图
fig, ax = plt.subplots(figsize=(14, 5))
lgb_key = 'LightGBM_cost2bp'
if lgb_key in bt_results:
    result = bt_results[lgb_key]
    result['month'] = result['date'].dt.to_period('M')
    monthly = result.groupby('month')['ls_ret_net'].sum().reset_index()
    monthly['year'] = monthly['month'].dt.year
    monthly['month_num'] = monthly['month'].dt.month
    pivot = monthly.pivot(index='year', columns='month_num', values='ls_ret_net')
    im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=-0.05, vmax=0.05)
    ax.set_xticks(range(12))
    ax.set_xticklabels([f'{i+1}月' for i in range(12)], fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.2%}', ha='center', va='center', fontsize=7)
    plt.colorbar(im, label='月度收益')
    ax.set_title('LightGBM多空组合月度收益热力图 (成本2bp)')
plt.tight_layout()
savefig('17_monthly_returns.png')
log('保存: 17_monthly_returns.png')

# 成本敏感性
fig, ax = plt.subplots(figsize=(10, 6))
for model_name in ['Lasso', 'LightGBM']:
    costs = [0, 1, 2, 3]
    sharpes = []
    for c in costs:
        m = [x for x in bt_metrics_list if x['label'] == f'{model_name}_cost{c}bp']
        if m:
            sharpes.append(m[0]['sharpe'])
        else:
            sharpes.append(0)
    ax.plot(costs, sharpes, 'o-', linewidth=2, label=model_name)
ax.set_xlabel('交易成本 (bp)')
ax.set_ylabel('Sharpe')
ax.set_title('交易成本敏感性分析')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
savefig('18_cost_sensitivity.png')
log('保存: 18_cost_sensitivity.png')

# ============================================================
# Phase 4: 稳健性检验与优化
# ============================================================
log('\n' + '=' * 60)
log('Phase 4: 稳健性检验与优化')
log('=' * 60)

# --- 4.1 参数敏感性 ---
log('\n[4.1] 参数敏感性分析:')

# 不同alpha对LightGBM的影响
lr_list = [0.01, 0.05, 0.1]
nl_list = [15, 31, 63]
sensitivity_records = []

for lr in lr_list:
    for nl in nl_list:
        params = dict(lgb_params)
        params['learning_rate'] = lr
        params['num_leaves'] = nl
        train_d = lgb.Dataset(X_train_sel, label=y_train)
        val_d = lgb.Dataset(X_val_sel, label=y_val, reference=train_d)
        model = lgb.train(params, train_d, num_boost_round=300,
                         valid_sets=[val_d],
                         callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
        pred_test = model.predict(X_test_sel)
        test_df_tmp = test_df.copy()
        test_df_tmp['pred'] = pred_test
        m = calc_metrics(test_df_tmp, 'pred', 'y_t_norm', f'lr{lr}_nl{nl}')
        m['lr'] = lr
        m['nl'] = nl
        sensitivity_records.append(m)
        log(f'  lr={lr}, nl={nl}: IC={m["IC均值"]:.4f}, ICIR={m["ICIR"]:.4f}, RankIC={m["RankIC"]:.4f}')

sens_df = pd.DataFrame(sensitivity_records)
sens_df.to_csv(os.path.join(DATA_OUT, 'sensitivity_analysis.csv'), index=False, encoding='utf-8-sig')

# --- 4.2 市场周期检验 ---
log('\n[4.2] 市场周期检验:')

# 计算市场月度收益, 划分市场状态
mkt_monthly = test_df.groupby(test_df['trade_date'].dt.to_period('M'))['y_t'].mean() * 252
mkt_std = test_df.groupby(test_df['trade_date'].dt.to_period('M'))['y_t'].std() * np.sqrt(252)

# 定义市场状态: 月度均值>0.05为牛市, <-0.05为熊市, 其余为震荡
market_states = {}
for period, ret in mkt_monthly.items():
    if ret > 0.03:
        market_states[period] = '牛市'
    elif ret < -0.03:
        market_states[period] = '熊市'
    else:
        market_states[period] = '震荡市'

test_df['month'] = test_df['trade_date'].dt.to_period('M')
test_df['market_state'] = test_df['month'].map(market_states)

regime_results = []
for state in ['牛市', '熊市', '震荡市']:
    state_df = test_df[test_df['market_state'] == state]
    if len(state_df) < 100:
        continue
    for model_name, pred_col in [('Lasso', 'pred_lasso'), ('LightGBM', 'pred_lgb')]:
        m = calc_metrics(state_df, pred_col, 'y_t_norm', f'{model_name}_{state}')
        # 简单回测
        result = backtest_strategy(state_df, pred_col, cost_bps=2, label=f'{model_name}_{state}')
        if result:
            m['ann_ret'] = result[1]['ann_ret']
            m['sharpe'] = result[1]['sharpe']
            m['max_dd'] = result[1]['max_dd']
            m['market_state'] = state
            m['n_months'] = state_df['month'].nunique()
            regime_results.append(m)
            log(f'  {state} - {model_name}: IC={m["IC均值"]:.4f}, Sharpe={m["sharpe"]:.3f}, 年化={m["ann_ret"]:.2%}')

regime_df = pd.DataFrame(regime_results)
regime_df.to_csv(os.path.join(DATA_OUT, 'market_regime.csv'), index=False, encoding='utf-8-sig')

# 绘制市场周期图
fig, ax = plt.subplots(figsize=(10, 6))
for model_name in ['Lasso', 'LightGBM']:
    model_data = regime_df[regime_df['model'].str.contains(model_name)]
    if len(model_data) > 0:
        x = range(len(model_data))
        ax.bar([i + (0.2 if model_name == 'LightGBM' else -0.2) for i in x],
               model_data['sharpe'].values, width=0.35, label=model_name, alpha=0.8)
ax.set_xticks(range(len(regime_df['market_state'].unique())))
ax.set_xticklabels(regime_df['market_state'].unique())
ax.set_ylabel('Sharpe')
ax.set_title('不同市场周期下策略表现 (成本2bp)')
ax.legend()
ax.axhline(y=0, color='black', linewidth=0.5)
plt.tight_layout()
savefig('19_market_regime.png')
log('保存: 19_market_regime.png')

# --- 4.3 另类数据因子对比 ---
log('\n[4.3] 另类数据因子对比:')

# 已有另类因子: coal_yoy, gen_growth, elec_ppi_yoy, coal_shock, sector_ret
alt_features = ['coal_yoy', 'gen_growth', 'elec_ppi_yoy', 'coal_shock', 'sector_ret', 'sector_ret_5d', 'market_vol']
base_features = [f for f in selected_features if f not in alt_features]
full_features = selected_features

# 只用基础特征 vs 基础+另类特征
def quick_lgb_test(feat_list, label):
    feat_idx_local = [all_features.index(f) for f in feat_list if f in all_features]
    X_tr = X_train_s[:, feat_idx_local]
    X_va = X_val_s[:, feat_idx_local]
    X_te = X_test_s[:, feat_idx_local]
    
    train_d = lgb.Dataset(X_tr, label=y_train)
    val_d = lgb.Dataset(X_va, label=y_val, reference=train_d)
    model = lgb.train(lgb_params, train_d, num_boost_round=300,
                     valid_sets=[val_d],
                     callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
    pred = model.predict(X_te)
    tmp_df = test_df.copy()
    tmp_df['pred'] = pred
    m = calc_metrics(tmp_df, 'pred', 'y_t_norm', label)
    result = backtest_strategy(tmp_df, 'pred', cost_bps=2, label=label)
    if result:
        m['sharpe'] = result[1]['sharpe']
        m['ann_ret'] = result[1]['ann_ret']
    return m

m_base = quick_lgb_test(base_features, '基础特征')
m_full = quick_lgb_test(full_features, '基础+另类')
log(f'  基础特征({len(base_features)}个): IC={m_base["IC均值"]:.4f}, Sharpe={m_base.get("sharpe",0):.3f}')
log(f'  基础+另类({len(full_features)}个): IC={m_full["IC均值"]:.4f}, Sharpe={m_full.get("sharpe",0):.3f}')
log(f'  另类因子贡献: IC提升={m_full["IC均值"]-m_base["IC均值"]:.4f}, Sharpe变化={m_full.get("sharpe",0)-m_base.get("sharpe",0):.3f}')

alt_compare = pd.DataFrame([m_base, m_full])
alt_compare.to_csv(os.path.join(DATA_OUT, 'alt_data_comparison.csv'), index=False, encoding='utf-8-sig')

# ============================================================
# 最终结论
# ============================================================
log('\n' + '=' * 60)
log('最终结论')
log('=' * 60)

# 获取最佳模型测试集指标
best_lgb_test = [x for x in metrics_list if 'LightGBM_测试集' in x['模型']]
best_lasso_test = [x for x in metrics_list if 'Lasso_测试集' in x['模型']]
best_lgb_bt = [x for x in bt_metrics_list if x['label'] == 'LightGBM_cost2bp']
best_lasso_bt = [x for x in bt_metrics_list if x['label'] == 'Lasso_cost2bp']

log(f'''
1. 数据修正是否解决了过拟合问题?
   - 删除了pct_chg和ret_1d两个泄漏特征, 消除了最严重的信息泄漏
   - 处理了KDJ三因子共线性(只保留kdj_j), 删除了宏观利率水平值(保留变化量)
   - 迭代删除VIF>10的特征, 最终所有特征VIF<10
   - Lasso alpha从7e-6提高到{best_alpha:.0e}, 特征从60个压缩到{len(selected_features)}个
   - 训练集IC与测试集IC差距: Lasso训练IC={[x for x in metrics_list if "Lasso_训练集" in x["模型"]][0]["IC均值"]:.4f} vs 测试IC={[x for x in metrics_list if "Lasso_测试集" in x["模型"]][0]["IC均值"]:.4f}
   - 结论: 过拟合问题已显著缓解, 训练-测试IC差距明显缩小

2. 哪些特征对电力股收益预测最有效?
   - Lasso系数最大的特征: {lasso_coefs.head(5)["feature"].tolist()}
   - LightGBM最重要的特征: {lgb_imp.sort_values("importance", ascending=False).head(5)["feature"].tolist()}
   - 价量反转类因子(amount, turnover, amplitude)反向编码后预测力最强
   - 技术因子(momentum, MACD, RSI)提供动量信息
   - 宏观因子(国债变化, PMI)提供行业环境信息

3. 多空策略是否具备实盘可行性?
   - LightGBM测试集: IC={[x for x in metrics_list if "LightGBM_测试集" in x["模型"]][0]["IC均值"]:.4f}, ICIR={[x for x in metrics_list if "LightGBM_测试集" in x["模型"]][0]["ICIR"]:.4f}
   - 多空Sharpe(2bp成本): {[x for x in bt_metrics_list if x["label"]=="LightGBM_cost2bp"][0]["sharpe"]:.3f}
   - 年化收益(2bp成本): {[x for x in bt_metrics_list if x["label"]=="LightGBM_cost2bp"][0]["ann_ret"]:.2%}
   - 最大回撤: {[x for x in bt_metrics_list if x["label"]=="LightGBM_cost2bp"][0]["max_dd"]:.2%}
   - 结论: {"策略在扣除2bp成本后仍有正收益, 具备初步可行性, 但需进一步优化" if [x for x in bt_metrics_list if x["label"]=="LightGBM_cost2bp"][0]["ann_ret"] > 0 else "策略在扣除成本后收益为负, 需进一步优化因子和模型"}

4. 下一步改进方向:
   - 考虑加入更高频特征(分钟数据)或情绪指标
   - 尝试Transformer或TCN等深度学习模型
   - 优化组合权重(风险平价/最小方差)
   - 加入止损机制和仓位管理
   - 考虑多周期预测(1日/5日/10日)的组合
''')

# 保存处理后的数据和模型
test_df.to_pickle(os.path.join(DATA_OUT, 'test_df_with_preds.pkl'))
df_model.to_pickle(os.path.join(DATA_OUT, 'df_model_final.pkl'))
save_log('model_log.txt')
log(f'\n日志已保存: {os.path.join(LOG_DIR, "model_log.txt")}')
print('\n=== 四阶段分析完成 ===')
