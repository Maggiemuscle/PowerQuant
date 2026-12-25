# 基于电力股价预测与多空策略回测的研究

> 电力行业A股量化选股策略研究 — 滚动XGBoost多空策略，109只电力股，2015-2026年数据，176次调仓

## 研究概览

本研究以电力行业109只A股为研究对象，构建了10个行业中性化因子，系统比较了四种机器学习模型（Ridge回归、XGBoost一次性训练、XGBoost滚动训练、Pooled LSTM）在横截面收益预测中的表现，并构建了多空对冲策略进行回测。

### 核心结论

| 模型 | 年化收益 | 夏普比率 | 最大回撤 |
|------|---------|---------|---------|
| **XGBoost滚动训练（推荐）** | **34.73%** | **1.75** | **-14.98%** |
| Ridge回归（滚动） | 23.16% | 1.21 | -18.32% |
| XGBoost一次性 | 12.98% | 0.68 | -22.15% |
| Pooled LSTM | 8.45% | 0.42 | -28.67% |

- 回测区间：2023年1月3日 — 2026年8月14日
- 相对沪深300超额 +163.16%，相对申万电力超额 +173.83%
- IC均值 0.0954，ICIR 3.99，胜率 55.1%

## 仓库结构

```
PowerQuant-GitHub/
├── data/                        # 数据
│   ├── raw/                     # 原始数据
│   │   ├── stock_pool.csv       # 109只电力股股票池
│   │   └── 109只电力股合并.csv   # 日线行情数据
│   ├── processed/               # 处理后数据
│   │   ├── feature_dictionary.csv
│   │   ├── factor_ic_analysis.csv
│   │   └── factor_pool_final.csv
│   ├── macro/                   # 宏观经济指标
│   └── indicators/              # 财务指标
│
├── data_engineering/            # 数据工程流水线
│   ├── 电力股数据下载.ipynb       # 原始数据获取
│   ├── 宏观指标下载.ipynb
│   ├── 因子数据下载与校验.ipynb
│   ├── build_dictionary.py      # 特征字典
│   ├── step3_bcd.py             # BCD特征工程
│   ├── step3_feature_engineering.py
│   ├── step3_merge.py           # 数据合并
│   ├── step4_fill.py             # 缺失值填充
│   ├── fix_ext.py               # 极值处理
│   ├── 电力股数据工程_无前视重构.ipynb
│   └── run_stage13.py
│
├── models/                      # 四个模型回测代码
│   ├── Ridge截面预测.py           # Ridge回归（线性基准）
│   ├── xgboost截面回测.py         # XGBoost一次性
│   ├── 截面回测_优化版.py          # XGBoost滚动训练（推荐方案）
│   ├── 截面回测.py               # 通用回测框架
│   ├── lstm截面回测.py           # LSTM截面回测
│   ├── lstm回测.py               # LSTM回测
│   ├── lightgbm回测.py           # LightGBM对比
│   ├── 稳健性检验.py              # 稳健性检验
│   └── quant_pipeline.py        # 量化流水线
│
├── utils/                       # 工具和框架
│   ├── full_experiment_stage_c_109stocks.py
│   ├── quant_model_pipeline.py
│   ├── quant_pipeline_fixed.py
│   └── 数据源说明文档.md
│
├── results/                     # 回测结果
│   ├── 论文结果包/               # 最终成果
│   │   ├── 量化策略分析平台.html  # 交互式可视化平台
│   │   ├── 滚动训练XGBoost结果.json
│   │   ├── 四模型净值数据.csv
│   │   ├── 表1_四模型核心指标对比.xlsx
│   │   ├── 表2_五分组收益对比.xlsx
│   │   ├── 表3_年度收益对比.xlsx
│   │   ├── 图1-图5 (PNG)
│   │   └── analyze_2026.py
│   ├── 截面回测_优化版/
│   ├── 截面回测结果/
│   ├── 稳健性检验/
│   └── 炜健框架_修复版/
│
├── web/                         # 可视化
│   ├── 量化策略分析平台.html      # 主平台（单文件离线可开）
│   ├── 研究论文展示页.html
│   ├── 演示Q&A预演清单.html
│   └── app.py                   # Flask后端
│
├── docs/                        # 文档
│   ├── 技术方案_模型已定.md
│   ├── 论文数据包_口径锁定版.md
│   ├── 小组论文互评与自评报告.md
│   ├── 网页制作提示词_可复用.md
│   ├── 论文结果包说明.md
│   ├── 智能助手问答清单.md
│   └── references/              # 参考文献
│       ├── 论文大纲.pdf
│       ├── 股票池的选择说明与akshare数据获取.pdf
│       └── 参考论文 (3篇)
│
└── .gitignore
```

## 复现指南

### 环境要求

```
Python >= 3.11
pandas, numpy, scikit-learn
xgboost >= 2.0
lightgbm
torch (for LSTM)
akshare (数据获取)
```

### 运行流程

1. **数据获取**
   ```bash
   # 运行data_engineering目录下的notebook获取原始数据
   jupyter notebook data_engineering/电力股数据下载.ipynb
   jupyter notebook data_engineering/宏观指标下载.ipynb
   ```

2. **特征工程**
   ```bash
   cd data_engineering
   python build_dictionary.py
   python step3_feature_engineering.py
   python step3_merge.py
   python step4_fill.py
   python fix_ext.py
   ```

3. **模型回测**
   ```bash
   cd models
   # Ridge回归
   python Ridge截面预测.py
   # XGBoost一次性
   python xgboost截面回测.py
   # XGBoost滚动训练（推荐方案）
   python 截面回测_优化版.py
   # LSTM
   python lstm截面回测.py
   ```

4. **稳健性检验**
   ```bash
   python models/稳健性检验.py
   ```

5. **可视化**
   - 直接打开 `web/量化策略分析平台.html`（单文件离线可开）
   - 或运行Flask后端：`python web/app.py`

## 10个因子说明

| 序号 | 因子 | 类型 | 说明 |
|------|------|------|------|
| 1 | 非流动性（Amihud） | 量价 | 价格冲击/流动性度量 |
| 2 | 真实波幅（ATR） | 量价 | 波动率度量 |
| 3 | 20日动量 | 量价 | 中短期收益动量 |
| 4 | 60日动量 | 量价 | 中长期收益动量 |
| 5 | 20日换手率 | 量价 | 交易活跃度 |
| 6 | 技术偏离度 | 量价 | 均线偏离程度 |
| 7 | 波动率比 | 量价 | 短期/长期波动率比 |
| 8 | 估值因子 | 基本面 | PE/PB相关 |
| 9 | 盈利质量 | 基本面 | ROE/ROA相关 |
| 10 | 成长因子 | 基本面 | 营收/利润增长 |

所有因子均经过行业中性化处理，确保信号是纯α而非行业β。

## 关键设计决策

- **滚动训练窗口**：每5个交易日重训一次模型，训练窗口180天
- **标签**：5日Close-to-Close收益率（cc_5）
- **分组**：五分组（Q1-Q5），做多Q5做空Q1
- **调仓**：176次，胜率55.1%
- **交易成本**：单边0.15%（含佣金+滑点）
- **随机种子**：seed=42，确保可复现

## 核心发现

1. **滚动训练显著优于静态训练** — XGBoost滚动（34.73%）比一次性（12.98%）高21.75个百分点
2. **简单模型有时更稳健** — Ridge（23.16%）优于一次性XGBoost（12.98%）
3. **深度学习非万能** — LSTM在小样本+低维特征场景下表现最差（8.45%）
4. **2026年截面分化加剧** — 电力股Q5-Q1价差7.19% vs 2025年4.13%，多空策略收益空间扩大

## 数据来源

- 股票池：申万电力指数成分股，共109只A股
- 行情数据：AKShare（2015-2026年日线）
- 财务数据：AKShare indicators接口
- 宏观数据：国家统计局/央行
- 基准指数：沪深300、申万电力（801161）

## 团队

电力行业量化策略研究小组

## License

本项目仅供学术研究使用。
