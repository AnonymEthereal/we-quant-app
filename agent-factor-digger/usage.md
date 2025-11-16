# RD-Agent 使用指南

## 目录

1. [项目简介](#项目简介)
2. [核心概念](#核心概念)
3. [安装配置](#安装配置)
4. [应用场景](#应用场景)
5. [用户界面](#用户界面)
6. [开发指南](#开发指南)
7. [常见问题](#常见问题)

---

## 项目简介

**RD-Agent** 是由微软开源的 AI 驱动的研发自动化框架，专注于自动化工业界最关键的研发流程，特别是数据驱动的 AI 场景。

### 核心特性

- 🤖 **自主研发流程**：自动化从假设提出到实验验证的完整循环
- 📊 **数据驱动**：专注于量化交易、数据科学、模型开发等数据密集型场景
- 🔄 **持续迭代**：通过实践反馈不断学习和改进
- 🏆 **业界领先**：当前在 MLE-bench 排行榜上位列第一
- 🔌 **灵活集成**：支持多种 LLM 后端（OpenAI、DeepSeek、Azure 等）

### 项目信息

- **版本**：v0.8.0
- **开源协议**：MIT License
- **GitHub**：https://github.com/microsoft/RD-Agent
- **文档**：https://rdagent.readthedocs.io/en/latest/
- **平台支持**：Linux（主要）

---

## 核心概念

### 研发工作流

RD-Agent 实现了一个完整的研发闭环：

```
假设生成 → 实验设计 → 代码实现 → 执行验证 → 反馈分析 → 迭代优化
```

### 两种角色模式

1. **Copilot（副驾驶模式）**
   - 按照人类指令执行任务
   - 自动化重复性工作
   - 适合明确目标的场景

2. **Agent（自主代理模式）**
   - 自主提出想法和假设
   - 探索性研究和优化
   - 适合开放性研发任务

---

## 安装配置

### 系统要求

- **操作系统**：Linux（推荐）
- **Python 版本**：3.10+
- **Docker**：必须安装且可无 sudo 运行

### 基础安装

#### 1. 安装 Docker

```bash
# 验证 Docker 安装
docker run hello-world

# 如果失败，请按照 Docker 官方文档安装
# https://docs.docker.com/engine/install/
```

#### 2. 创建 Python 环境

```bash
# 使用 conda 创建环境
conda create -n rdagent python=3.10
conda activate rdagent
```

#### 3. 安装 RD-Agent

```bash
# 标准用户安装
pip install rdagent

# 开发者安装（从源码）
git clone https://github.com/microsoft/RD-Agent
cd RD-Agent
make dev
```

### 配置 LLM 后端

RD-Agent 使用 LiteLLM 支持多种模型提供商。

#### 配置方式 1：OpenAI

在项目根目录创建 `.env` 文件：

```bash
# .env 文件
CHAT_MODEL=gpt-4o
EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=your_api_key_here
```

#### 配置方式 2：DeepSeek

```bash
# .env 文件
CHAT_MODEL=deepseek/deepseek-chat
DEEPSEEK_API_KEY=your_deepseek_key
EMBEDDING_MODEL=litellm_proxy/BAAI/bge-m3
```

#### 配置方式 3：Azure OpenAI

```bash
# .env 文件
CHAT_MODEL=azure/gpt-4o
AZURE_API_KEY=your_azure_key
AZURE_API_BASE=https://your-resource.openai.azure.com
AZURE_API_VERSION=2024-02-01
EMBEDDING_MODEL=azure/text-embedding-ada-002
```

#### 配置方式 4：自定义 API Base

```bash
# .env 文件
CHAT_MODEL=gpt-4o
OPENAI_API_KEY=your_key
OPENAI_API_BASE=https://your-custom-endpoint.com/v1
```

### 环境变量说明

| 变量名 | 说明 | 示例 |
|--------|------|------|
| `CHAT_MODEL` | 聊天模型名称 | `gpt-4o`, `deepseek/deepseek-chat` |
| `EMBEDDING_MODEL` | 嵌入模型名称 | `text-embedding-3-small` |
| `OPENAI_API_KEY` | OpenAI API 密钥 | `sk-...` |
| `DEEPSEEK_API_KEY` | DeepSeek API 密钥 | `...` |
| `AZURE_API_KEY` | Azure API 密钥 | `...` |

---

## 应用场景

RD-Agent 提供多个开箱即用的应用场景，每个场景都针对特定领域优化。

### 1. Finance Quant Agent（金融量化代理）

**适用场景**：量化交易策略研究和开发

#### 功能特点

- 自动化全栈量化研究流程
- 因子-模型协同优化
- 基于 Qlib 框架的回测
- 支持 CSI300 等金融数据集

#### 快速开始

```bash
# 激活环境
conda activate rdagent

# 运行金融量化代理
rdagent fin_quant
```

#### 工作流程

1. **假设生成**：基于市场分析提出交易假设
2. **因子开发**：创建和实现交易因子
3. **模型训练**：使用机器学习模型
4. **回测验证**：在历史数据上测试策略
5. **结果分析**：评估性能指标
6. **迭代优化**：根据反馈改进策略

#### 配置选项

在 `.env` 文件中添加：

```bash
# 演化迭代次数
EVOLUTION_ITERATIONS=10

# 动作选择策略
ACTION_SELECTION=bandit  # 可选：'llm', 'random'

# 因子实现超时（秒）
FACTOR_TIMEOUT=300
```

#### 数据集配置

默认使用 Qlib 的 CSI300 数据：
- **训练期**：2008-2014
- **验证期**：2015-2016
- **测试期**：2017-2020

---

### 2. Finance Data Agent（金融数据代理）

**适用场景**：自动化金融因子研究

#### 功能特点

- 迭代演化交易因子
- 系统化市场模式分析
- 自动化策略开发

#### 快速开始

```bash
rdagent fin_factor
```

#### 工作流程

1. **假设生成**：提出初始交易假设
2. **因子创建**：定义新的金融因子（名称、描述、公式）
3. **因子实现**：编码因子逻辑
4. **回测验证**：使用 Qlib 在 CSI300 上测试
5. **反馈分析**：分析结果并优化

---

### 3. Finance Data Copilot（金融数据副驾驶）

**适用场景**：从研究报告中提取量化因子

#### 功能特点

- 自动提取研究报告中的交易见解
- 系统化因子设计和实现
- 与 Qlib 集成进行回测

#### 快速开始

```bash
# 准备研究报告（PDF 格式）
mkdir -p git_ignore_folder/reports
# 将报告放入上述目录

# 运行副驾驶
rdagent fin_factor_report --report-folder=git_ignore_folder/reports
```

#### 配置选项

```bash
# .env 文件
MAX_FACTORS_PER_EXP=10000  # 每个实验的最大因子数
REPORT_LIMIT=10000          # 要处理的最大报告数
```

---

### 4. Finance Model Agent（金融模型代理）

**适用场景**：量化交易模型的自动化开发

#### 快速开始

```bash
rdagent fin_model
```

#### 工作流程

1. **假设生成**：基于领域知识提出模型假设
2. **模型创建**：将假设转化为具体任务
3. **模型实现**：编码和迭代改进
4. **回测验证**：使用 Qlib 和 Alpha158 因子
5. **反馈分析**：评估性能并优化

#### 默认配置

- **市场**：CSI300
- **数据期间**：2008-01-01 至 2020-08-01
- **因子集**：Alpha158（20个因子）

---

### 5. General Model Copilot（通用模型副驾驶）

**适用场景**：从学术论文中提取和实现机器学习模型

#### 功能特点

- 解析学术论文
- 自动提取模型架构和参数
- 生成可执行的 PyTorch 代码
- 验证张量形状和逻辑正确性

#### 支持的数据类型

- 📊 表格数据
- 📈 时序数据
- 🕸️ 图数据

#### 快速开始

```bash
# 准备论文 PDF
rdagent general_model --report-file-path=/path/to/paper.pdf
```

#### 工作原理

1. **Reader（阅读器）**：解析论文并提取结构化信息
2. **Evolving Coder（演化编码器）**：将信息转换为代码并迭代优化

---

### 6. Data Science Agent（数据科学代理）

**适用场景**：自动化机器学习任务（Kaggle、自定义数据集）

#### 功能特点

- 自动化特征工程
- 模型选择和调优
- 支持多种数据类型（图像、文本、时序等）
- 迭代性能优化

#### 快速开始

```bash
# 基本命令
rdagent data_science --competition <Competition_ID>

# 示例：ARF 12小时预测任务
rdagent data_science --competition arf-12-hours-prediction-task
```

#### 数据集准备

创建以下目录结构：

```
ds_data/
└── custom_data/
    ├── train.csv          # 训练数据
    ├── test.csv           # 测试数据
    ├── description.md     # 数据集描述
    ├── valid.csv          # 验证数据（可选）
    └── scoring.py         # 评分脚本（可选）
```

#### 配置环境

```bash
# 设置数据路径
dotenv set DS_LOCAL_DATA_PATH /path/to/ds_data

# 设置运行环境（docker 或 conda）
dotenv set DS_CODER_COSTEER_ENV_TYPE docker
```

#### 可视化结果

```bash
rdagent ui --port 8501 --log-dir ./log --data_science True
```

#### 评估结果

```bash
rdagent grade_summary --log-folder=./log
```

---

### 7. Fine-tuning an Existing Model（微调现有模型）

**适用场景**：在预训练模型基础上继续训练

#### 目录结构

```
ds_data/
└── custom_data/
    ├── train.csv
    ├── test.csv
    └── prev_model/
        ├── models/          # 先前的模型检查点
        │   └── best_model.pth
        └── main.py          # 原始训练/推理脚本
```

#### 快速开始

```bash
# 设置环境变量
dotenv set DS_LOCAL_DATA_PATH /path/to/ds_data
dotenv set DS_CODER_COSTEER_ENV_TYPE docker

# 运行微调
dotenv run -- python rdagent/app/finetune/data_science/loop.py --competition <Competition_ID>
```

#### 超时配置

```bash
# 调试模式超时（默认 1 小时）
dotenv set DS_DEBUG_TIMEOUT 3600

# 完整运行超时（默认 3 小时）
dotenv set DS_FULL_TIMEOUT 10800
```

#### 工作原理

**首次运行**：
1. 检测 `prev_model/models` 目录
2. 加载最新检查点
3. 基于现有代码准备微调
4. 保存微调后的权重到 `./workspace_input/models`

**后续运行**：
1. 检查 `./workspace_input/models` 中的检查点
2. 如果存在则跳过微调
3. 直接进行预测/提交

---

## 用户界面

RD-Agent 提供 Web 应用来可视化研发过程。

### 启动 UI

```bash
# 基本命令
rdagent ui --port 8080 --log-dir ./log

# 启用调试模式
rdagent ui --port 8080 --log-dir ./log --debug

# 数据科学场景
rdagent ui --port 8080 --log-dir ./log --data_science True
```

访问 http://localhost:8080 打开界面。

### 界面功能

1. **场景选择**
   - Qlib Model（量化模型）
   - Qlib Factor（量化因子）
   - Data Mining（数据挖掘）
   - Model from Paper（论文模型）
   - Kaggle

2. **查看模式**
   - **All Loops**：完整场景执行
   - **Next Loop**：单个研发循环
   - **One Evolving**：单个开发步骤
   - **refresh logs**：刷新日志显示

3. **调试模式**（使用 `--debug` 启用）
   - 单步运行按钮
   - 显示保存的对象信息

### 使用步骤

1. 打开侧边栏
2. 选择预定义场景
3. 配置日志路径
4. 选择查看模式
5. 探索研发过程细节

---

## 开发指南

### 开发环境设置

```bash
# 克隆仓库
git clone https://github.com/microsoft/RD-Agent
cd RD-Agent

# 设置开发环境
make dev

# 运行代码检查
make lint

# 自动修复代码风格问题
make auto-lint
```

### 项目结构

```
📂 RD-Agent/
├── 📂 rdagent/
│   ├── 📂 core/           # 抽象框架类（基础架构）
│   ├── 📂 components/     # 可重用组件
│   ├── 📂 scenarios/      # 特定功能实现
│   ├── 📂 app/            # 场景特定应用
│   └── 📂 log/            # 日志和可视化
├── 📂 scripts/            # 实用脚本
├── 📂 test/               # 测试文件
└── 📄 conf.py             # 配置文件
```

### 核心组件说明

#### 1. Core（核心框架）

位于 `rdagent/core/`，包含：
- 抽象基类
- 框架接口定义
- 通用工作流逻辑

#### 2. Components（组件）

位于 `rdagent/components/`，包含：
- 可跨场景复用的模块
- 假设生成器
- 实验执行器
- 反馈分析器

#### 3. Scenarios（场景）

位于 `rdagent/scenarios/`，包含：
- 特定领域的实现
- 金融场景
- 数据科学场景
- 模型研发场景

#### 4. App（应用）

位于 `rdagent/app/`，包含：
- 场景特定的应用程序
- CLI 入口点
- 配置管理

### 关键 API 参考

#### Hypothesis（假设）类

```python
from rdagent.core.proposal import Hypothesis

# 表示研究假设
hypothesis = Hypothesis(
    description="RNN 模型可以捕获时序数据中的模式",
    domain="金融时序预测",
    assumptions=["数据具有时序依赖性"],
    expected_outcomes=["提高预测准确率"]
)
```

#### ExpGen（实验生成器）类

```python
from rdagent.core.proposal import ExpGen

class MyExpGen(ExpGen):
    def gen(self, trace):
        """基于跟踪生成实验"""
        # 实现逻辑
        pass
```

#### Experiment2Feedback（实验反馈）类

```python
from rdagent.core.proposal import Experiment2Feedback

class MyFeedbackGen(Experiment2Feedback):
    def generate_feedback(self, experiment):
        """从已执行实验生成反馈"""
        # 实现逻辑
        pass
```

### 贡献指南

1. **代码风格**
   - 遵循 PEP 8 规范
   - 使用 `make lint` 检查代码
   - 使用 `make auto-lint` 自动修复

2. **提交流程**
   - Fork 仓库
   - 创建功能分支
   - 编写测试
   - 提交 Pull Request

3. **贡献者协议**
   - 需要签署 Microsoft CLA
   - 详情：https://cla.opensource.microsoft.com

---

## 常见问题

### 安装问题

#### Q1: Docker 权限错误

**问题**：运行 Docker 命令时提示权限不足

**解决方案**：
```bash
# 将用户添加到 docker 组
sudo usermod -aG docker $USER

# 重新登录或运行
newgrp docker

# 验证
docker run hello-world
```

#### Q2: pip 安装失败

**问题**：`pip install rdagent` 失败

**解决方案**：
```bash
# 更新 pip
pip install --upgrade pip

# 使用国内镜像（中国用户）
pip install rdagent -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 配置问题

#### Q3: API 密钥无效

**问题**：运行时提示 API 密钥错误

**解决方案**：
1. 检查 `.env` 文件是否在项目根目录
2. 确认环境变量名称正确（区分大小写）
3. 验证 API 密钥有效性
4. 重启终端或重新激活环境

#### Q4: 模型配置错误

**问题**：LLM 模型无法连接

**解决方案**：
```bash
# 测试 OpenAI 连接
curl https://api.openai.com/v1/models \
  -H "Authorization: Bearer YOUR_API_KEY"

# 检查 LiteLLM 文档
# https://docs.litellm.ai/docs/providers
```

### 运行问题

#### Q5: 内存不足

**问题**：运行大型任务时内存溢出

**解决方案**：
```bash
# 增加 Docker 内存限制
# 编辑 Docker 设置：Resources -> Memory

# 或使用更小的批次大小
# 在 .env 中添加：
BATCH_SIZE=16  # 减小批次大小
```

#### Q6: 执行超时

**问题**：任务执行时间过长被中断

**解决方案**：
```bash
# 增加超时时间
dotenv set DS_DEBUG_TIMEOUT 7200   # 2小时
dotenv set DS_FULL_TIMEOUT 21600   # 6小时
```

### 数据问题

#### Q7: 数据集路径错误

**问题**：找不到数据集文件

**解决方案**：
```bash
# 检查路径配置
dotenv get DS_LOCAL_DATA_PATH

# 设置正确路径（使用绝对路径）
dotenv set DS_LOCAL_DATA_PATH /absolute/path/to/ds_data

# 验证目录结构
ls -la /absolute/path/to/ds_data
```

#### Q8: Qlib 数据下载失败

**问题**：金融数据下载失败

**解决方案**：
```bash
# 手动下载 Qlib 数据
python -c "from qlib.data import D; D.calendar()"

# 或使用已有数据目录
# 在配置中指定 qlib 数据路径
```

### 性能问题

#### Q9: 运行速度慢

**优化建议**：
1. 使用更快的 LLM（如 GPT-4o-mini）
2. 减少迭代次数
3. 启用模型缓存
4. 使用本地 LLM（如 Ollama）

```bash
# .env 配置
CHAT_MODEL=gpt-4o-mini  # 使用更快的模型
EVOLUTION_ITERATIONS=5   # 减少迭代次数
```

#### Q10: 日志文件过大

**解决方案**：
```bash
# 定期清理旧日志
rm -rf log/old_logs_*

# 或使用日志轮转
# 在代码中配置 logging rotation
```

### 调试技巧

#### 启用详细日志

```bash
# 设置日志级别
export LOG_LEVEL=DEBUG

# 运行时查看详细输出
rdagent fin_quant --verbose
```

#### 使用调试模式

```bash
# 启用 UI 调试模式
rdagent ui --port 8080 --log-dir ./log --debug
```

#### 查看中间结果

```bash
# 检查工作空间
ls -la workspace_input/
ls -la workspace_output/

# 查看生成的代码
cat workspace_output/generated_code.py
```

### 获取帮助

- **GitHub Issues**：https://github.com/microsoft/RD-Agent/issues
- **文档**：https://rdagent.readthedocs.io/en/latest/
- **讨论区**：https://github.com/microsoft/RD-Agent/discussions

---

## 基准测试和评估

### 运行基准测试

```bash
# 运行因子实现基准
dotenv run -- python rdagent/app/benchmark/factor/eval.py

# 生成分析结果
dotenv run -- python rdagent/app/benchmark/factor/analysis.py
```

### 评估指标

- **成功率**：正确实现的任务百分比
- **执行时间**：完成任务所需时间
- **代码质量**：生成代码的可读性和效率
- **性能指标**：在测试集上的实际表现

---

## 高级用法

### 自定义场景

创建自定义场景的步骤：

1. **定义场景类**

```python
# rdagent/scenarios/my_scenario/scenario.py
from rdagent.core.scenario import Scenario

class MyScenario(Scenario):
    def __init__(self):
        super().__init__()
        # 初始化逻辑

    def run(self):
        # 场景执行逻辑
        pass
```

2. **实现组件**

```python
# 假设生成器
class MyHypothesisGen(HypothesisGen):
    def gen(self, trace):
        # 生成假设
        pass

# 实验生成器
class MyExpGen(ExpGen):
    def gen(self, trace):
        # 生成实验
        pass
```

3. **注册场景**

```python
# rdagent/app/my_app.py
from rdagent.scenarios.my_scenario import MyScenario

def main():
    scenario = MyScenario()
    scenario.run()
```

### 集成自定义 LLM

```python
# 配置自定义 LLM 提供商
import os
os.environ["CUSTOM_LLM_API_KEY"] = "your_key"
os.environ["CHAT_MODEL"] = "custom/model-name"
```

### 批量处理

```bash
# 批量处理多个数据集
for dataset in dataset1 dataset2 dataset3; do
    rdagent data_science --competition $dataset
done
```

---

## 最佳实践

### 1. 环境管理

- 为每个项目创建独立的 conda 环境
- 使用 `.env` 文件管理敏感信息
- 定期备份配置文件

### 2. 资源管理

- 监控 Docker 容器资源使用
- 设置合理的超时时间
- 定期清理临时文件和日志

### 3. 实验管理

- 使用有意义的实验名称
- 记录实验参数和结果
- 利用 UI 可视化实验过程

### 4. 代码管理

- 版本控制生成的代码
- 审查和优化生成的代码
- 编写测试验证功能

### 5. 性能优化

- 选择合适的模型（速度 vs 质量）
- 启用缓存减少 API 调用
- 并行运行独立任务

---

## 相关资源

### 学术论文

- **"Towards Data-Centric Automatic R&D"**
  - 介绍 RD2Bench 评估框架

- **"Collaborative Evolving Strategy for Automatic Data-Centric Development" (Co-STEER)**
  - arXiv 2024
  - 详述协作演化策略方法论

### 相关项目

- **Qlib**：量化投资平台（https://github.com/microsoft/qlib）
- **LiteLLM**：统一 LLM API 接口（https://github.com/BerriAI/litellm）
- **MLE-Bench**：机器学习工程基准测试

### 社区资源

- **GitHub 仓库**：https://github.com/microsoft/RD-Agent
- **文档网站**：https://rdagent.readthedocs.io/
- **Issue 跟踪**：https://github.com/microsoft/RD-Agent/issues
- **讨论区**：https://github.com/microsoft/RD-Agent/discussions

---

## 许可和政策

### 开源许可

- **许可证**：MIT License
- **版权**：Microsoft Corporation

### 贡献政策

- 贡献需签署 Microsoft CLA
- CLA 详情：https://cla.opensource.microsoft.com

### 行为准则

- 遵循 Microsoft 开源行为准则
- 问题报告：opencode@microsoft.com

### 商标使用

- 使用微软商标需遵循微软商标和品牌指南
- 不得造成混淆或暗示微软赞助

---

## 更新日志

查看完整更新日志：https://github.com/microsoft/RD-Agent/releases

---

## 结语

RD-Agent 是一个强大且灵活的 AI 研发自动化框架，特别适合：

- 🏦 **金融科技**：量化交易、因子研究、风险建模
- 📊 **数据科学**：特征工程、模型调优、竞赛解决方案
- 🔬 **学术研究**：论文实现、实验验证、方法比较
- 🚀 **工业应用**：自动化研发流程、持续优化

通过自动化繁琐的研发任务，RD-Agent 让研究人员和开发者能够专注于更高层次的创新和决策。

**立即开始你的 AI 驱动研发之旅！**

```bash
pip install rdagent
rdagent fin_quant  # 或选择其他场景
```

---

*文档版本：v0.8.0*
*最后更新：2025-11*
*反馈和建议：https://github.com/microsoft/RD-Agent/issues*