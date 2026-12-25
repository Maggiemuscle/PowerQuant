# -*- coding: utf-8 -*-
"""
04_Pooled_LSTM
========================================
Pooled LSTM模型
- 将所有股票的序列放在一起训练（Pooled方式）
- 输入：前seq_len天的因子序列
- 输出：未来5日收益预测
- 使用验证集早停
- 需要PyTorch环境

注意：运行时间较长（CPU约2分钟/训练）
"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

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


# ===== LSTM模型定义 =====
class PooledLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def forward(self, x):
        """
        x: (batch, seq_len, input_dim)
        """
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)
        last_out = lstm_out[:, -1, :]  # 取最后一个时间步 (batch, hidden)
        pred = self.fc(last_out).squeeze(-1)  # (batch,)
        return pred


def build_sequences(df, seq_len=20):
    """
    为每只股票构建序列样本
    返回: X (n_samples, seq_len, n_factors), y (n_samples,), keys (n_samples,)
    """
    all_X, all_y, all_keys = [], [], []
    
    for code, g in df.groupby('code6'):
        g = g.sort_values('trade_date').reset_index(drop=True)
        if len(g) < seq_len + 1:
            continue
        
        values = g[FACTOR_COLS].values
        labels = g[LABEL_COL].values
        dates = g['trade_date'].values
        
        for i in range(seq_len - 1, len(g)):
            # 输入：前seq_len天的因子（i-seq_len+1 到 i）
            X_i = values[i - seq_len + 1:i + 1]
            # 标签：第i天的未来5日收益
            y_i = labels[i]
            
            if np.isnan(y_i):
                continue
            if np.isnan(X_i).any():
                continue
            
            all_X.append(X_i)
            all_y.append(y_i)
            all_keys.append(f"{code}_{pd.Timestamp(dates[i]).strftime('%Y-%m-%d')}")
    
    return np.array(all_X), np.array(all_y), np.array(all_keys)


def run_lstm(train_df, val_df, test_df, seq_len=20, hidden_dim=64, num_layers=2,
             batch_size=512, epochs=50, lr=1e-3, patience=10):
    """
    训练Pooled LSTM并回测
    """
    print(f"\n{'='*60}")
    print(f"Pooled LSTM (seq_len={seq_len}, hidden={hidden_dim}, layers={num_layers})")
    print(f"{'='*60}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")
    
    # 构建序列
    print("构建训练序列...")
    X_train, y_train, _ = build_sequences(train_df, seq_len)
    print(f"  训练样本: {len(X_train):,}")
    
    print("构建验证序列...")
    X_val, y_val, _ = build_sequences(val_df, seq_len)
    print(f"  验证样本: {len(X_val):,}")
    
    # 转成Tensor
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    y_val_t = torch.FloatTensor(y_val).to(device)
    
    # 模型
    input_dim = len(FACTOR_COLS)
    model = PooledLSTM(input_dim, hidden_dim, num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # 训练（带早停）
    print(f"\n训练模型（最多{epochs}轮，早停patience={patience}）...")
    best_val_loss = float('inf')
    best_epoch = 0
    no_improve = 0
    
    n_train = len(X_train_t)
    
    for epoch in range(epochs):
        # 训练
        model.train()
        train_losses = []
        perm = torch.randperm(n_train)
        
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            batch_x = X_train_t[idx]
            batch_y = y_train_t[idx]
            
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        # 验证
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
        
        avg_train_loss = np.mean(train_losses)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}: train_loss={avg_train_loss:.6f}, val_loss={val_loss:.6f}")
        
        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            no_improve = 0
            # 保存最佳权重
            best_state = model.state_dict().copy()
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  早停于 epoch {epoch+1}，最佳 epoch = {best_epoch}")
                break
    
    # 加载最佳权重
    model.load_state_dict(best_state)
    print(f"最佳验证损失: {best_val_loss:.6f} (epoch {best_epoch})")
    
    # 测试集预测
    print("\n测试集预测...")
    test_clean = test_df.dropna(subset=FACTOR_COLS + [LABEL_COL]).copy()
    X_test, y_test, keys_test = build_sequences(test_clean, seq_len)
    print(f"  测试样本: {len(X_test):,}")
    
    model.eval()
    test_preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), batch_size):
            batch_x = torch.FloatTensor(X_test[i:i + batch_size]).to(device)
            pred = model(batch_x).cpu().numpy()
            test_preds.extend(pred)
    
    test_preds = np.array(test_preds)
    
    # 组装预测结果
    pred_df = pd.DataFrame({
        'key': keys_test,
        'pred': test_preds,
        'actual': y_test,
    })
    pred_df['code6'] = pred_df['key'].str.split('_').str[0]
    pred_df['trade_date'] = pd.to_datetime(pred_df['key'].str.split('_').str[1])
    
    # 合并回测
    test_with_pred = test_df.merge(pred_df[['code6', 'trade_date', 'pred']],
                                   on=['code6', 'trade_date'], how='inner')
    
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
    
    return model, result, pred_df


if __name__ == '__main__':
    # 加载数据
    train_df, val_df, test_df, scaler = load_and_preprocess()
    
    # 训练并回测
    model, result, pred_df = run_lstm(train_df, val_df, test_df)
    
    print("\n✓ Pooled LSTM完成")
