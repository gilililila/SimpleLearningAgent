# 🎓 LearningAgent — 本地个人 AI 学习助手 (RAG & LangGraph)

LearningAgent 是一个专门为学术论文和教材学习设计的本地个人 AI 学习助手。它基于 RAG (Retrieval-Augmented Generation) 检索增强生成技术和 LangGraph 状态机框架，以 **笔记本 (Notebook)** 作为核心工作空间，支持文献管理、智能对话问答、结构化学习计划生成与任务追踪、开/闭卷测验自测及学习看板数据分析等闭环学习功能。

---

## 🌟 核心特性

1. **🗂 笔记本 (Notebook) 隔离机制**：
   - 以笔记本为维度隔离文献数据与对话上下文。
   - 每个笔记本拥有独立的本地 PDF 文件夹与 LanceDB 向量数据表。
   - 切换笔记本时，系统自动通过 SQLite 恢复其历史消息、当前模式 (mode) 和测验进度。

2. **💬 智能论文 RAG 问答**：
   - 采用滑动窗口分块 (PyMuPDF 提取 + 滑动切片) 和 SiliconFlow 的重排 (BGE-Reranker) 机制，检索高度准确。
   - AI 回答中会清晰标注引用的文献来源 (例如 `[来源 1: 论文名称.pdf]`)，方便溯源。

3. **📅 学习路线图 (Plan) 与任务追踪**：
   - 根据笔记本内已上传的论文，一键生成结构化的学习计划。
   - 支持通过交互指令进行计划微调（如输入 `/plan 把第三天内容缩减一半`）。
   - 前端提供 TODO 任务勾选区，自动与后台的 Markdown 学习路线图同步。

4. **📝 进度感知测验评估 (Quiz)**：
   - **闭卷测验** 与 **边测边学 (开卷测验)** 两种模式。
   - **进度感知**：优先针对已学完 (TODO 已勾选) 的知识点出题；若没有已勾选任务，则自动对论文 Introduction / Abstract 等基础部分进行摸底自测。
   - 边测边学支持 2 次 AI 提示。支持跳过题目和退出测验。自测结果自动计入数据库并提供详细解析。

5. **📊 可视化学习看板 (Dashboard)**：
   - 实时统计已上传文献数、对话互动轮数、学习计划完成度。
   - 可视化展示**历史测试得分率曲线** (LinePlot) 和**开卷 vs 闭卷得分均分对比图** (BarPlot)。

---

## 🛠 技术栈

- **后端 Web 框架**: FastAPI
- **前端交互界面**: Gradio (单进程挂载运行)
- **Agent 编排与流控**: LangGraph (基于 `SqliteSaver` 提供跨会话状态持久化)
- **向量数据库**: LanceDB (本地存储)
- **关系数据库**: SQLite (通过 `sqlite3` 同步操作，存储笔记本/文档元数据、历史聊天、测验记录及 checkpoints)
- **PDF 解析与切分**: PyMuPDF + 滑动窗口切片算法
- **大模型 & RAG API**: SiliconFlow API (提供统一的 LLM 文本生成、BGE 向量嵌入与 BGE 重排服务)

---

## 🚀 快速开始

### 1. 环境准备
确保已安装 Python 3.11+ 和 `uv` 包管理器。

```bash
cd learning-agent
# 创建虚拟环境
uv venv
# 激活虚拟环境 (Windows)
.venv\Scripts\activate
# 安装依赖
uv sync
```

### 2. 配置环境变量
复制并在根目录下配置 `.env` 文件，填入您的 SiliconFlow 密钥（可前往 SiliconFlow 官网免费注册并获取额度）：

```env
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
SILICONFLOW_API_KEY=sk-your-siliconflow-api-key-here

# 推荐大语言模型名称 (可根据需要修改，需确保 SiliconFlow 账户中具有额度)
LLM_MODEL=Qwen/Qwen3-8B
# 文本向量化模型名称 (1024 维度)
EMBEDDING_MODEL=BAAI/bge-m3
# 文本重排模型名称
RERANK_MODEL=BAAI/bge-reranker-v2-m3
```

### 3. 一键启动
运行统一启动脚本：

```bash
uv run python run.py
```
终端会输出：
```text
🚀 LearningAgent 正在启动...
👉 请在浏览器访问: http://127.0.0.1:8000
```
在浏览器中打开该链接即可开始使用！

---

## 📂 项目结构

```text
learning-agent/
├── run.py                 # 统一启动脚本 (FastAPI + Gradio 挂载)
├── main.py                # 项目入口 (重定向到 run.py)
├── pyproject.toml         # 依赖配置文件 (uv pip/sync)
├── .env                   # SiliconFlow 密钥与模型配置
├── data/                  # 运行时本地数据目录 (gitignored)
│   ├── db.sqlite3         # SQLite3 数据库 (元数据 + LangGraph 检查点)
│   ├── lancedb/           # LanceDB 向量数据库
│   └── notebooks/         # 各个笔记本单独的 PDF 存放与学习计划路线图
├── backend/
│   ├── __init__.py
│   ├── config.py          # 环境变量与 Settings 配置
│   ├── database.py        # SQLite 数据库表初始化与 CRUD 操作
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py        # LLM 抽象基类
│   │   └── siliconflow.py # SiliconFlow API Client (对话、嵌入、重排)
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── chunker.py     # 滑动窗口切片算法
│   │   ├── reranker.py    # 检索重排包装
│   │   └── store.py       # LanceDB 数据库适配封装
│   └── agents/
│       ├── __init__.py
│       ├── state.py       # LangGraph 状态 state 定义 (AgentState & QuizState)
│       ├── nodes.py       # state 节点定义 (RAG问答、计划生成更新、自测流程)
│       └── graph.py       # LangGraph 工作流图构建与编译 (集成 SqliteSaver)
└── frontend/
    ├── __init__.py
    └── app.py             # Gradio 4-Tab 交互式界面设计
```
