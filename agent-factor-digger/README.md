# 英伟达股价预测 - AI 因子挖掘项目

> 使用 Microsoft RD-Agent 自动挖掘量化因子，预测英伟达（NVIDIA）股价

## 📋 项目简介

这个项目使用 AI 驱动的 **RD-Agent** 框架，自动挖掘和优化用于英伟达股价预测的量化因子（Factor）。

### 什么是因子？

**因子（Factor）** = **特征（Feature）**，是用于预测股价的输入变量。

传统方法需要人工设计因子，而 **RD-Agent** 可以：
- ✅ 自动生成新的因子假设
- ✅ 自动实现为 Python 代码
- ✅ 自动在历史数据上回测
- ✅ 自动基于反馈迭代优化

## 🚀 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
conda create -n nvidia-factor python=3.10
conda activate nvidia-factor

# 安装依赖
pip install rdagent qlib pandas numpy scikit-learn yfinance matplotlib
```

### 2. 配置 API 密钥

创建 `.env` 文件：

```bash
# OpenAI 配置
CHAT_MODEL=gpt-4o
EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your-api-key-here

# RD-Agent 配置
EVOLUTION_ITERATIONS=20
ACTION_SELECTION=bandit
```

### 3. 准备数据

```bash
python prepare_nvidia_data.py
```

这会下载：
- 英伟达 (NVDA) 的历史数据
- 相关股票（AMD、Intel、台积电等）
- 市场基准（QQQ、SPY）

### 4. 测试自定义因子

```bash
python custom_factors.py
```

查看预定义的因子性能。

### 5. 运行 AI 因子挖掘

```bash
# 完全自动挖掘
rdagent fin_factor

# 或使用完整量化策略
rdagent fin_quant
```

### 6. 监控过程

在另一个终端启动可视化界面：

```bash
rdagent ui --port 8080 --log-dir ./log
```

然后在浏览器打开 http://localhost:8080

## 📁 项目结构

```
nvidia-factor-project/
├── .env                          # 环境变量配置
├── README.md                     # 本文件
├── nvidia_factor_guide.md        # 详细实施指南
├── usage.md                      # RD-Agent 使用文档
│
├── prepare_nvidia_data.py        # 数据下载脚本
├── custom_factors.py             # 自定义因子库
│
├── nvidia_data/                  # 原始数据目录
│   ├── NVDA.csv
│   ├── AMD.csv
│   └── ...
│
├── log/                          # RD-Agent 日志
│   └── rdagent.log
│
└── analysis/                     # 分析结果
    ├── nvda_overview.png
    ├── factors_visualization.png
    └── factors_test_result.csv
```

## 💡 核心功能

### 1. 自动因子挖掘

RD-Agent 会自动：
1. 提出因子假设（如"GPU 市场动量与股价相关"）
2. 设计因子公式
3. 实现为 Python 代码
4. 在历史数据上回测
5. 分析性能并迭代优化

### 2. 预定义因子库

项目包含 7 个预定义因子：

| 因子名称 | 说明 | 类型 |
|---------|------|------|
| `gpu_momentum` | GPU 市场动量 | 动量 |
| `vol_adj_return` | 波动率调整收益 | 风险调整 |
| `pv_divergence` | 量价背离 | 技术指标 |
| `trend_strength` | 趋势强度 (ADX) | 趋势 |
| `mean_reversion` | 均值回归 | 均值回归 |
| `rsi` | 相对强弱指标 | 技术指标 |
| `macd` | MACD 信号 | 技术指标 |

### 3. 多数据源集成

自动下载并整合：
- 英伟达及竞争对手（AMD、Intel）
- 供应链相关（台积电）
- 主要客户（微软、谷歌、亚马逊等）
- 市场基准（纳斯达克100、标普500）

## 📊 使用示例

### 示例 1：测试单个因子

```python
from custom_factors import NvidiaFactors
import pandas as pd

# 加载数据
df = pd.read_csv('./nvidia_data/NVDA.csv', index_col=0, parse_dates=True)

# 计算因子
factors = NvidiaFactors()
df['momentum'] = factors.gpu_momentum(df['close'], df['volume'])

# 查看结果
print(df[['close', 'momentum']].tail())
```

### 示例 2：因子有效性分析

```python
# 计算未来收益
df['future_return'] = df['close'].pct_change(5).shift(-5)

# 计算相关性（信息系数 IC）
ic = df['momentum'].corr(df['future_return'])
print(f"IC = {ic:.4f}")
```

### 示例 3：使用 RD-Agent 自动挖掘

```bash
# 基础配置
export EVOLUTION_ITERATIONS=30

# 运行因子挖掘
rdagent fin_factor

# 查看日志
tail -f log/rdagent.log
```

## 📈 预期结果

运行完整流程后，你会获得：

1. **因子库**：AI 发现的新因子及其代码
2. **性能报告**：每个因子的 IC、ICIR、夏普比率等指标
3. **回测结果**：历史表现和收益曲线
4. **最佳组合**：优化后的因子组合权重

## 🛠️ 进阶用法

### 自定义研究想法

创建 `research_ideas.md`：

```markdown
# 研究想法

## 想法 1：AI 热度因子
- 假设：AI 行业热度与英伟达股价正相关
- 理由：英伟达是 AI 芯片主要供应商
- 数据源：新闻热度、搜索趋势
```

然后运行：

```bash
rdagent fin_factor_report --report-folder=./
```

### 集成外部数据

```python
# 添加宏观经济数据
import yfinance as yf

# 下载半导体指数
soxx = yf.Ticker("SOXX").history(period="5y")

# 计算相对强度
df['vs_semiconductor'] = df['close'] / soxx['Close']
```

## 📚 详细文档

- **[完整实施指南](nvidia_factor_guide.md)** - 详细的步骤和代码示例
- **[RD-Agent 使用手册](usage.md)** - RD-Agent 的全面使用说明
- **[官方文档](https://rdagent.readthedocs.io/)** - RD-Agent 官方文档

## 🔧 故障排除

### 问题：Docker 权限错误

```bash
# 解决方案
sudo usermod -aG docker $USER
newgrp docker
```

### 问题：API 密钥无效

检查：
1. `.env` 文件是否在项目根目录
2. API 密钥是否正确
3. 是否重启了终端

### 问题：数据下载失败

```bash
# 使用代理或更换数据源
export HTTP_PROXY=your-proxy
python prepare_nvidia_data.py
```

## 🎯 下一步

1. **短期（1-2周）**
   - ✅ 完成环境搭建
   - ✅ 运行第一次因子挖掘
   - ✅ 理解生成的因子

2. **中期（1-2月）**
   - 积累更多数据
   - 尝试不同因子类型
   - 优化模型性能

3. **长期（3-6月）**
   - 建立完整交易系统
   - 实盘验证
   - 持续监控改进

## 🔗 相关资源

- **RD-Agent GitHub**: https://github.com/microsoft/rd-agent
- **Qlib**: https://github.com/microsoft/qlib
- **yfinance**: https://github.com/ranaroussi/yfinance

