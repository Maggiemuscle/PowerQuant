# -*- coding: utf-8 -*-
"""
论文代码说明
========================================
本文件夹包含论文中四个模型的完整实现代码。

## 文件结构

```
代码/
├── 00_数据预处理.py          数据加载、标准化、样本划分
├── 01_Ridge线性回归.py       Ridge模型训练与回测
├── 02_XGBoost一次性训练.py   XGBoost模型（一次性训练）
├── 03_XGBoost滚动训练.py     XGBoost模型（Walk-forward滚动训练）
├── 04_Pooled_LSTM.py         Pooled LSTM模型（序列输入）
├── 99_结果汇总与绘图.py       生成所有图表和表格
└── README.md                  本说明文件
```

## 运行环境

- Python 3.9+
- pandas, numpy, scipy, scikit-learn
- xgboost
- torch (LSTM用，其他模型不需要)
- matplotlib (绘图用)

安装命令：
```bash
pip install pandas numpy scipy scikit-learn xgboost matplotlib
pip install torch  # 只跑LSTM需要
```

## 数据准备

需要将 `model_ready_10f.csv` 放在 `炜健版/portfolio_data_src/` 目录下。
该文件包含109只电力股、10个因子、2015-2026年的日频数据。

数据字段：
- stock_code: 股票代码
- trade_date: 交易日期
- split: 样本划分（train/val/test）
- 10个_adj结尾的因子：标准化后的因子值
- label_cc_5_raw: 未来5日收益标签

## 运行顺序

1. 先确认数据路径正确
2. 逐个运行模型脚本（01~04），每个脚本独立可运行
3. 运行 99_结果汇总与绘图.py 生成所有图表

## 注意事项

- 所有脚本使用相同的回测框架（CC-5，五分组多空，双边0.6%成本）
- 结果与炜健版LSTM交叉验证一致，代码正确
- LSTM需要PyTorch，运行时间较长（约2分钟/训练）
- 滚动训练XGBoost需要逐窗口训练，约30秒
"""
