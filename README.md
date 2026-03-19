# AlphaLens

**AlphaLens** 是一个基于 **CrewAI + Ollama + Deepseek-R1** 的本地股票分析多智能体系统。

用自然语言提问（如"分析AAPL近3个月走势"），系统自动完成：
- 从本地金融知识库检索相关背景知识
- 解析用户意图，提取股票代码、分析类型、时间范围
- 自动生成并执行 Python 分析代码（yfinance 获取真实行情）
- 生成技术指标图表（均线、RSI、MACD 等）
- 输出中文专业分析报告，并保存为 Markdown 文件

**所有计算在本地完成，无需 OpenAI 或其他云端 API。**

---

## 项目架构

```
用户输入自然语言查询
        ↓
  ┌─────────────┐
  │  RAG Agent  │  从 ChromaDB 向量库检索相关金融知识
  └──────┬──────┘
         ↓
  ┌──────────────┐
  │ Parser Agent │  解析股票代码、分析类型、时间范围 → JSON
  └──────┬───────┘
         ↓
  ┌─────────────┐
  │ Coder Agent │  生成 yfinance + matplotlib 可执行代码
  └──────┬──────┘
         ↓
  ┌──────────────────────────┐
  │ CodeExecutor（沙箱执行）  │  真正运行代码，获取真实行情数据
  └──────┬───────────────────┘
         ↓
  ┌───────────────┐
  │ Report Agent  │  根据执行输出撰写中文分析报告
  └──────┬────────┘
         ↓
  figures/ 图表 + reports/ Markdown 报告
```

---

## 技术栈

| 层级 | 技术 |
|------|------|
| 智能体框架 | CrewAI + LiteLLM |
| 本地 LLM | Ollama + Deepseek-R1（8b 或其他规格） |
| 向量数据库 | ChromaDB |
| 股票数据 | yfinance（Yahoo Finance） |
| 可视化 | Matplotlib |
| 数据处理 | Pandas、NumPy |
| 模型微调（可选） | PEFT (LoRA)、TRL (SFT/PPO) |
| MCP 工具服务（可选） | FastMCP |
| 数据验证 | Pydantic |

---

## 项目结构

```
AlphaLens/
├── main.py          # 主入口：运行 Crew、执行代码、生成报告
├── config.py        # 全局配置（Ollama URL、模型名、代理、路径）
├── agents.py        # 5 个 CrewAI Agent 定义
├── tasks.py         # 任务链编排（RAG → 解析 → 代码生成）
├── executor.py      # 代码沙箱执行器（真实运行、捕获输出）
├── rag_store.py     # ChromaDB 向量知识库初始化与检索
├── schemas.py       # Pydantic 数据模型
├── visualizer.py    # 独立图表生成工具（价格/均线/RSI）
├── dataset.py       # 11 条金融训练样本数据集
├── mcp_server.py    # FastMCP 工具服务（可独立运行）
├── finetune.py      # SFT 监督微调（LoRA）
├── ppo_train.py     # PPO 强化学习训练
├── test_system.py   # 集成测试
├── requirements.txt # Python 依赖
├── figures/         # 生成的图表 PNG（运行后自动创建，不纳入版本控制）
├── reports/         # 生成的 Markdown 分析报告（运行后自动创建，不纳入版本控制）
├── chroma_db/       # ChromaDB 向量库持久化目录（运行后自动创建，不纳入版本控制）
└── data/
    └── cache/       # 图表缓存目录（运行后自动创建，不纳入版本控制）
```

---

## 环境要求

- Python 3.10+
- [Ollama](https://ollama.com) 已安装并运行
- 能访问 Yahoo Finance（中国大陆需配置代理，见下文）

---

## 安装步骤

### 第一步：安装并启动 Ollama

从 https://ollama.com 下载安装对应系统的版本，然后拉取模型：

```bash
# 拉取模型（8b 约 5GB，显存不足可换 1.5b）
ollama pull deepseek-r1:8b

# 启动服务（保持此终端窗口运行）
ollama serve
```

验证服务正常：
```bash
curl http://localhost:11434/api/tags
```
返回 JSON 即表示正常。

> **注意**：Windows 安装 Ollama 后会自动在后台运行，无需手动 `ollama serve`。
> macOS/Linux 需要手动执行 `ollama serve`。

---

### 第二步：创建 Python 虚拟环境

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

---

### 第三步：安装依赖

```bash
pip install -r requirements.txt
pip install litellm
```

> **说明**：`litellm` 是 CrewAI 调用 Ollama 的必要中间层，单独安装。

---

### 第四步：配置代理（中国大陆必须）

Yahoo Finance 在中国大陆无法直接访问，需要配置代理。

编辑 `config.py`，将代理地址改为你本地的代理端口：

```python
_PROXY = "http://127.0.0.1:7897"   # 改为你的代理地址和端口
os.environ['HTTP_PROXY'] = _PROXY
os.environ['HTTPS_PROXY'] = _PROXY
```

同样修改 `executor.py` 第 22、23 行：

```python
os.environ.setdefault('HTTP_PROXY', 'http://127.0.0.1:7897')   # 改为你的端口
os.environ.setdefault('HTTPS_PROXY', 'http://127.0.0.1:7897')
```

常见代理端口：Clash 默认 `7890`，V2Ray 默认 `1080`，根据自己的客户端填写。

> 海外用户无需配置，直接删除 `config.py` 中的代理相关三行即可。

---

### 第五步：确认模型配置

打开 `config.py`，确认模型名与你拉取的一致：

```python
MODEL_NAME = "deepseek-r1:8b"   # 改为你实际拉取的模型 tag
```

查看已安装模型：
```bash
ollama list
```

---

## 运行

```bash
python main.py
```

按提示输入分析需求，例如：

```
请输入股票分析需求: 分析AAPL近3个月走势
请输入股票分析需求: 计算TSLA的RSI和MACD指标
请输入股票分析需求: 对比AAPL和MSFT近1个月涨跌幅
```

直接回车使用默认查询：`分析AAPL近1个月价格走势并绘制图表`

### 输出结果

运行完成后：

| 输出 | 路径 |
|------|------|
| 图表文件 | `figures/*.png` |
| Markdown 报告 | `reports/report_YYYYMMDD_HHMMSS.md` |
| 终端分析文字 | 直接打印 |

Markdown 报告包含图表嵌入、中文分析报告、原始数据输出，用 VS Code / Typora 等打开可完整预览。

---

## 可选功能

### 独立 MCP 工具服务

```bash
python mcp_server.py
```

暴露 3 个工具供外部调用：
- `get_stock_price`：获取最新价格和涨跌幅
- `get_stock_info`：公司基本面（行业、PE、市值、52周高低）
- `calculate_indicators`：计算 MA20、MA60、RSI、波动率

### 独立图表生成

```bash
python visualizer.py
```

直接生成 AAPL 的价格均线图和 RSI 图，保存到 `data/cache/`。

### 模型微调（需要 GPU）

```bash
# SFT 监督微调
python finetune.py

# PPO 强化学习
python ppo_train.py
```

> 微调需要约 16GB 显存，基础模型从 HuggingFace 自动下载（需访问 huggingface.co）。

---

## 常见问题

**Q：Ollama 连接失败 / Connection refused**
- 确认 `ollama serve` 已运行
- Windows 用户检查系统托盘是否有 Ollama 图标
- 访问 http://localhost:11434 确认服务响应

**Q：模型响应很慢**
- 8b 模型在 CPU 上每次推理需要 30~120 秒，属正常现象
- 有独立显卡（≥6GB 显存）会显著加快速度
- 显存不足可换 `deepseek-r1:1.5b`（`ollama pull deepseek-r1:1.5b`）

**Q：yfinance 报 Too Many Requests 或无法获取数据**
- Yahoo Finance 有请求频率限制，等待 5~10 分钟再试
- 中国大陆用户确认代理已正确配置且正常运行

**Q：图表中文显示为方框（乱码）**
- 已在 `executor.py` 中配置 Microsoft YaHei 字体，Windows 默认支持
- macOS/Linux 用户若出现乱码，将字体改为系统已安装的中文字体：
  ```python
  matplotlib.rcParams['font.sans-serif'] = ['PingFang SC']  # macOS
  matplotlib.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']  # Linux
  ```

**Q：ChromaDB duplicate IDs 警告**
- 知识库重复初始化产生的无害警告，不影响功能
- 删除 `./chroma_db` 目录可完全重置知识库

**Q：`OPENAI_API_KEY is required` 错误**
- 说明 `litellm` 未安装，执行：`pip install litellm`

---

## 免责声明

- 本项目**仅供学习和技术研究**，不构成任何投资建议或推荐
- 股票数据来源于 Yahoo Finance，存在延迟，**不适用于实时交易决策**
- 模型生成的代码经过自动修复但仍可能出错，每次运行结果可能不同
- 本系统会在本地**自动执行 AI 生成的 Python 代码**，请勿在生产环境或不受信任的网络环境中使用
- 作者不对因使用本系统造成的任何直接或间接损失（包括但不限于投资损失）承担责任
