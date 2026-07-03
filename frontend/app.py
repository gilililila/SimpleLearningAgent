# -*- coding: utf-8 -*-
"""
LearningAgent — Gradio 前端应用
提供 4 个 Tab: 对话与学习、学习计划、测验评估、学习看板
"""

import gradio as gr
import pandas as pd
import uuid
import os
import shutil

import fitz  # PyMuPDF

from backend.database import (
    init_sqlite_db,
    get_notebooks_list,
    add_notebook_to_db,
    get_docs_in_notebook,
    save_uploaded_pdf,
    delete_document_from_db,
    get_chat_history,
    get_quiz_trends,
    get_quiz_mode_averages,
    delete_notebook_from_db,
)
from backend.agents.graph import get_app_graph
from backend.llm.siliconflow import SiliconFlowClient
from backend.rag.store import LanceDBStore
from backend.rag.chunker import slide_chunking

llm_client = SiliconFlowClient()
vector_store = LanceDBStore()

# ==================== 自定义 CSS ====================

custom_css = """
/* 深色高端主题 */
.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto;
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
}
.gr-button.primary {
    background: linear-gradient(135deg, #238636 0%, #2ea043 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}
.gr-button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(46, 160, 67, 0.4) !important;
}
.gr-button.stop {
    background: linear-gradient(135deg, #da3633 0%, #f85149 100%) !important;
    border: none !important;
}
#app-title {
    text-align: center;
    background: linear-gradient(90deg, #58a6ff, #bc8cff, #f778ba);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.2em;
    font-weight: 800;
    margin-bottom: 0.5em;
}
.subtitle {
    text-align: center !important;
    color: #8b949e !important;
    font-size: 1.05em !important;
    margin-bottom: 1.5em !important;
}
"""


# ==================== 工具函数 ====================

def _extract_nb_id(selection: str) -> str | None:
    """从下拉选项字符串 'name (id_prefix)' 提取完整 notebook_id"""
    if not selection:
        return None
    # 格式: "笔记本名 (id前8位)"
    id_part = selection.split("(")[-1].rstrip(")")
    notebooks = get_notebooks_list()
    for nid, name in notebooks:
        if nid.startswith(id_part):
            return nid
    return None


# ==================== 回调函数 ====================


def load_initial_data():
    """页面加载时初始化：刷新笔记本列表"""
    notebooks = get_notebooks_list()
    choices = [f"{name} ({nid[:8]})" for nid, name in notebooks]
    return gr.update(choices=choices, value=None)


def create_notebook(name: str):
    """创建新笔记本"""
    if not name or not name.strip():
        return gr.update(), "⚠️ 请输入笔记本名称", gr.update()
    clean_name = name.strip()
    nb_id = add_notebook_to_db(clean_name)
    # 创建笔记本本地目录
    os.makedirs(f"./data/notebooks/{nb_id}/papers", exist_ok=True)
    # 刷新列表
    notebooks = get_notebooks_list()
    choices = [f"{n} ({nid[:8]})" for nid, n in notebooks]
    new_val = f"{clean_name} ({nb_id[:8]})"
    return gr.update(choices=choices, value=new_val), f"✅ 笔记本「{clean_name}」创建成功", nb_id


def select_notebook(selection: str):
    """选择笔记本 → 更新所有面板"""
    if not selection:
        return None, [], [], gr.update(value="暂无学习计划，请点击「一键生成学习计划」或在聊天中输入 `/plan 生成学习计划`。")
    nb_id = _extract_nb_id(selection)
    if not nb_id:
        return None, [], [], gr.update(value="⚠️ 无法识别笔记本 ID")

    # 文档列表
    docs = get_docs_in_notebook(nb_id)
    doc_data = [[fname, chunks, created] for fname, chunks, created in docs]

    # 聊天历史
    history = get_chat_history(nb_id)
    chat_msgs = []
    for msg in history:
        chat_msgs.append({"role": msg["role"], "content": msg["content"]})

    # 学习计划
    plan_path = f"./data/notebooks/{nb_id}/plan-current.md"
    plan_text = ""
    if os.path.exists(plan_path):
        with open(plan_path, "r", encoding="utf-8") as f:
            plan_text = f.read()

    if not plan_text:
        plan_text = "暂无学习计划，请点击「一键生成学习计划」或在聊天中输入 `/plan 生成学习计划`。"

    return nb_id, doc_data, chat_msgs, plan_text


async def upload_pdf(files, notebook_id: str):
    """上传并处理 PDF 文件（提取文本 → 分块 → 向量化 → 存入 LanceDB）"""
    if not notebook_id:
        return "⚠️ 请先选择或创建一个笔记本", []
    if not files:
        return "⚠️ 请选择 PDF 文件", []

    results = []
    for file_path in files:
        try:
            filename = os.path.basename(file_path)
            # 复制到笔记本目录
            dest_dir = f"./data/notebooks/{notebook_id}/papers"
            os.makedirs(dest_dir, exist_ok=True)
            dest_path = os.path.join(dest_dir, filename)
            shutil.copy2(file_path, dest_path)

            # PyMuPDF 提取文本
            doc = fitz.open(dest_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()

            if not text.strip():
                results.append(f"⚠️ {filename}: PDF 中未提取到文本内容")
                continue

            # 滑动窗口分块
            chunks = slide_chunking(text, filename)

            # 向量化并存入 LanceDB
            vector_store.create_notebook_table(notebook_id)
            batch_size = 20
            total_chunks = 0
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                texts = [c["text"] for c in batch]
                vectors = await llm_client.embed(texts)
                records = []
                for c, v in zip(batch, vectors):
                    records.append({**c, "vector": v})
                vector_store.add_chunks(notebook_id, records)
                total_chunks += len(batch)

            # 保存元数据到 SQLite
            save_uploaded_pdf(notebook_id, filename, dest_path, total_chunks)
            results.append(f"✅ {filename}: {total_chunks} 个文本块已索引")

        except Exception as e:
            results.append(f"❌ {filename}: {str(e)}")

    # 刷新文档列表
    docs = get_docs_in_notebook(notebook_id)
    doc_data = [[fname, chunks, created] for fname, chunks, created in docs]
    return "\n".join(results), doc_data


async def send_message(message: str, chat_history: list, notebook_id: str):
    """发送聊天消息 → 调用 LangGraph → 获取 AI 回答"""
    if not message or not message.strip():
        return chat_history, ""
    if not notebook_id:
        chat_history = chat_history or []
        chat_history.append({"role": "user", "content": message})
        chat_history.append({"role": "assistant", "content": "⚠️ 请先选择或创建一个笔记本。"})
        return chat_history, ""

    chat_history = chat_history or []
    chat_history.append({"role": "user", "content": message})

    try:
        # 获取历史对话（最多 20 条）
        history = get_chat_history(notebook_id)

        app_graph = await get_app_graph()
        result = await app_graph.ainvoke(
            {
                "notebook_id": notebook_id,
                "mode": "chat",
                "user_message": message,
                "chat_history": history[-20:],
                "learning_plan": "",
                "quiz_mode": "closed_book",
                "quiz_state": {
                    "questions": [],
                    "current_index": 0,
                    "answers": [],
                    "scores": [],
                    "hints_used": 0,
                },
                "quiz_summary": "",
                "response": "",
            },
            config={"configurable": {"thread_id": notebook_id}},
        )
        answer = result.get("response", "抱歉，生成回答时出错。")
    except Exception as e:
        answer = f"❌ 错误：{str(e)}"

    chat_history.append({"role": "assistant", "content": answer})
    return chat_history, ""


async def generate_plan(notebook_id: str):
    """一键生成学习计划"""
    if not notebook_id:
        return "⚠️ 请先选择一个笔记本"

    try:
        history = get_chat_history(notebook_id)
        app_graph = await get_app_graph()
        result = await app_graph.ainvoke(
            {
                "notebook_id": notebook_id,
                "mode": "chat",
                "user_message": "/plan 请为我生成完整的学习计划",
                "chat_history": history[-10:],
                "learning_plan": "",
                "quiz_mode": "closed_book",
                "quiz_state": {
                    "questions": [],
                    "current_index": 0,
                    "answers": [],
                    "scores": [],
                    "hints_used": 0,
                },
                "quiz_summary": "",
                "response": "",
            },
            config={"configurable": {"thread_id": notebook_id}},
        )
        return result.get("response", "生成失败，请重试。")
    except Exception as e:
        return f"❌ 错误：{str(e)}"


async def update_plan_cmd(cmd: str, notebook_id: str):
    """通过指令修改学习计划"""
    if not notebook_id:
        return "⚠️ 请先选择一个笔记本"
    if not cmd or not cmd.strip():
        return "⚠️ 请输入修改指令"

    instruction = cmd.strip()
    if not instruction.startswith("/plan"):
        instruction = f"/plan {instruction}"

    try:
        history = get_chat_history(notebook_id)
        app_graph = await get_app_graph()
        result = await app_graph.ainvoke(
            {
                "notebook_id": notebook_id,
                "mode": "chat",
                "user_message": instruction,
                "chat_history": history[-10:],
                "learning_plan": "",
                "quiz_mode": "closed_book",
                "quiz_state": {
                    "questions": [],
                    "current_index": 0,
                    "answers": [],
                    "scores": [],
                    "hints_used": 0,
                },
                "quiz_summary": "",
                "response": "",
            },
            config={"configurable": {"thread_id": notebook_id}},
        )
        return result.get("response", "修改失败，请重试。")
    except Exception as e:
        return f"❌ 错误：{str(e)}"


def update_todo_checkboxes(notebook_id: str):
    """根据学习计划 Markdown 文件解析 TODO 列表"""
    if not notebook_id:
        return gr.update(choices=[], value=[])
    plan_path = f"./data/notebooks/{notebook_id}/plan-current.md"
    if not os.path.exists(plan_path):
        return gr.update(choices=[], value=[])
    with open(plan_path, "r", encoding="utf-8") as f:
        content = f.read()
    all_tasks: list[str] = []
    completed: list[str] = []
    for line in content.split("\n"):
        stripped = line.strip()
        if stripped.startswith("- [ ]"):
            task = stripped.replace("- [ ]", "", 1).strip()
            if task:
                all_tasks.append(task)
        elif stripped.startswith("- [x]"):
            task = stripped.replace("- [x]", "", 1).strip()
            if task:
                all_tasks.append(task)
                completed.append(task)
    return gr.update(choices=all_tasks, value=completed)


def save_todo_progress(selected_tasks: list, notebook_id: str):
    """保存 TODO 勾选进度到 Markdown 文件"""
    if not notebook_id:
        return "⚠️ 请先选择笔记本"
    plan_path = f"./data/notebooks/{notebook_id}/plan-current.md"
    if not os.path.exists(plan_path):
        return "暂无学习计划"
    with open(plan_path, "r", encoding="utf-8") as f:
        content = f.read()
    lines = content.split("\n")
    new_lines = []
    selected_set = set(selected_tasks or [])
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- [ ]") or stripped.startswith("- [x]"):
            task = stripped.replace("- [ ]", "", 1).replace("- [x]", "", 1).strip()
            if task in selected_set:
                new_lines.append(line.replace("- [ ]", "- [x]"))
            else:
                new_lines.append(line.replace("- [x]", "- [ ]"))
        else:
            new_lines.append(line)
    new_content = "\n".join(new_lines)
    with open(plan_path, "w", encoding="utf-8") as f:
        f.write(new_content)
    return new_content


# ==================== 测验回调 ====================


async def start_quiz(quiz_mode_label: str, notebook_id: str):
    """开始测验"""
    if not notebook_id:
        return (
            "⚠️ 请先选择笔记本",
            {},
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(value="", visible=False),
        )

    mode = "closed_book" if quiz_mode_label == "闭卷测验" else "open_book"

    try:
        app_graph = await get_app_graph()
        result = await app_graph.ainvoke(
            {
                "notebook_id": notebook_id,
                "mode": "quiz",
                "user_message": "__START__",
                "chat_history": [],
                "learning_plan": "",
                "quiz_mode": mode,
                "quiz_state": {
                    "questions": [],
                    "current_index": 0,
                    "answers": [],
                    "scores": [],
                    "hints_used": 0,
                },
                "quiz_summary": "",
                "response": "",
            },
            config={
                "configurable": {
                    "thread_id": f"{notebook_id}_quiz_{uuid.uuid4().hex[:8]}"
                }
            },
        )

        quiz_state = result.get("quiz_state", {})
        response = result.get("response", "题目生成失败")
        return (
            response,
            quiz_state,
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(value="", visible=False),
        )
    except Exception as e:
        return (
            f"❌ {str(e)}",
            {},
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(value=f"❌ 出错：{str(e)}", visible=True),
        )


async def submit_answer(
    answer: str,
    quiz_state_val: dict,
    notebook_id: str,
    quiz_mode_label: str,
):
    """提交测验答案"""
    mode = "closed_book" if quiz_mode_label == "闭卷测验" else "open_book"
    try:
        app_graph = await get_app_graph()
        result = await app_graph.ainvoke(
            {
                "notebook_id": notebook_id,
                "mode": "quiz",
                "user_message": answer,
                "chat_history": [],
                "learning_plan": "",
                "quiz_mode": mode,
                "quiz_state": quiz_state_val,
                "quiz_summary": "",
                "response": "",
            },
            config={"configurable": {"thread_id": f"{notebook_id}_quiz"}},
        )
        new_state = result.get("quiz_state", quiz_state_val)
        response = result.get("response", "")
        new_mode = result.get("mode", "quiz")

        if new_mode == "chat":  # 测验结束
            return (
                response,
                new_state,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                "",
                gr.update(value="", visible=False),
            )
        return (
            response,
            new_state,
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            "",
            gr.update(value="", visible=False),
        )
    except Exception as e:
        return (
            f"❌ {str(e)}",
            quiz_state_val,
            gr.update(),
            gr.update(),
            gr.update(),
            "",
            gr.update(value=f"❌ 出错：{str(e)}", visible=True),
        )


async def get_hint(
    quiz_state_val: dict, notebook_id: str, quiz_mode_label: str
):
    """获取测验提示"""
    mode = "closed_book" if quiz_mode_label == "闭卷测验" else "open_book"
    try:
        app_graph = await get_app_graph()
        result = await app_graph.ainvoke(
            {
                "notebook_id": notebook_id,
                "mode": "quiz",
                "user_message": "__HINT__",
                "chat_history": [],
                "learning_plan": "",
                "quiz_mode": mode,
                "quiz_state": quiz_state_val,
                "quiz_summary": "",
                "response": "",
            },
            config={"configurable": {"thread_id": f"{notebook_id}_quiz"}},
        )
        hint = result.get("response", "")
        return gr.update(value=hint, visible=True), result.get("quiz_state", quiz_state_val)
    except Exception as e:
        return gr.update(value=f"❌ {str(e)}", visible=True), quiz_state_val


async def skip_question(
    quiz_state_val: dict, notebook_id: str, quiz_mode_label: str
):
    """跳过当前测验题"""
    mode = "closed_book" if quiz_mode_label == "闭卷测验" else "open_book"
    try:
        app_graph = await get_app_graph()
        result = await app_graph.ainvoke(
            {
                "notebook_id": notebook_id,
                "mode": "quiz",
                "user_message": "__SKIP__",
                "chat_history": [],
                "learning_plan": "",
                "quiz_mode": mode,
                "quiz_state": quiz_state_val,
                "quiz_summary": "",
                "response": "",
            },
            config={"configurable": {"thread_id": f"{notebook_id}_quiz"}},
        )
        new_state = result.get("quiz_state", quiz_state_val)
        response = result.get("response", "")
        new_mode = result.get("mode", "quiz")

        if new_mode == "chat":
            return (
                response,
                new_state,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(value="", visible=False),
            )
        return (
            response,
            new_state,
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(value="", visible=False),
        )
    except Exception as e:
        return (
            f"❌ {str(e)}",
            quiz_state_val,
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(value=f"❌ 出错：{str(e)}", visible=True),
        )


# ==================== 看板回调 ====================


def refresh_dashboard(notebook_id: str):
    """刷新学习看板数据"""
    empty_trend = pd.DataFrame(columns=["时间", "得分率 (%)"])
    empty_mode = pd.DataFrame(columns=["测验模式", "平均得分率 (%)"])

    if not notebook_id:
        return 0, 0, 0, "0 / 0 (0%)", empty_trend, empty_mode

    # 文献数
    docs = get_docs_in_notebook(notebook_id)
    doc_count = len(docs)

    # 聊天轮数
    history = get_chat_history(notebook_id)
    chat_count = len([h for h in history if h["role"] == "user"])

    # 学习计划完成度
    plan_path = f"./data/notebooks/{notebook_id}/plan-current.md"
    completed_tasks = 0
    total_tasks = 0
    if os.path.exists(plan_path):
        with open(plan_path, "r", encoding="utf-8") as f:
            content = f.read()
        total_tasks = content.count("- [ ]") + content.count("- [x]")
        completed_tasks = content.count("- [x]")
    plan_rate = (
        int((completed_tasks / total_tasks) * 100) if total_tasks > 0 else 0
    )
    plan_str = f"{completed_tasks} / {total_tasks} ({plan_rate}%)"

    # 测验趋势
    trends = get_quiz_trends(notebook_id)
    if trends:
        df_trend = pd.DataFrame(trends, columns=["时间", "得分率 (%)"])
        df_trend["时间"] = pd.to_datetime(df_trend["时间"]).dt.strftime(
            "%m-%d %H:%M"
        )
        avg_quiz = int(df_trend["得分率 (%)"].mean())
    else:
        df_trend = empty_trend
        avg_quiz = 0

    # 模式对比
    avg_rates = get_quiz_mode_averages(notebook_id)
    if avg_rates:
        df_mode = pd.DataFrame(
            avg_rates, columns=["测验模式", "平均得分率 (%)"]
        )
        mode_map = {"closed_book": "闭卷测验", "open_book": "边测边学"}
        df_mode["测验模式"] = df_mode["测验模式"].map(mode_map)
    else:
        df_mode = empty_mode

    return doc_count, chat_count, avg_quiz, plan_str, df_trend, df_mode


# ==================== 构建 UI ====================


def build_ui() -> gr.Blocks:
    """构建完整的 Gradio Blocks 界面"""

    with gr.Blocks(
        theme=gr.themes.Monochrome(),
        css=custom_css,
        title="LearningAgent",
    ) as demo:
        # ---------- 标题 ----------
        gr.Markdown(
            "# 🎓 LearningAgent — 本地 AI 学习助手",
            elem_id="app-title",
        )
        gr.Markdown(
            "上传论文 PDF → 与 AI 对话学习 → 生成学习计划 → 测验巩固知识",
            elem_classes=["subtitle"],
        )

        # ---------- 全局状态 ----------
        active_notebook = gr.State(value=None)
        quiz_state_store = gr.State(value={})

        with gr.Tabs():
            # ================= Tab 1: 对话与学习 =================
            with gr.TabItem("💬 对话与学习"):
                with gr.Row():
                    # ---- 左侧面板: 笔记本 & 文献管理 ----
                    with gr.Column(scale=3):
                        gr.Markdown("### 🗂 笔记本与文献管理")
                        notebook_selector = gr.Dropdown(
                            label="选择笔记本",
                            choices=[],
                            interactive=True,
                        )
                        with gr.Row():
                            new_nb_name = gr.Textbox(
                                label="新建笔记本",
                                placeholder="例如: Transformer 解析",
                                scale=3,
                            )
                            btn_create_nb = gr.Button(
                                "🆕 创建", variant="primary", scale=1
                            )
                        nb_status = gr.Textbox(
                            label="状态", interactive=False, max_lines=1
                        )

                        gr.Markdown("---")
                        file_uploader = gr.File(
                            label="📎 上传论文 PDF",
                            file_count="multiple",
                            file_types=[".pdf"],
                        )
                        upload_status = gr.Textbox(
                            label="上传结果",
                            interactive=False,
                            max_lines=5,
                        )
                        docs_table = gr.Dataframe(
                            headers=["文档名称", "块数", "上传时间"],
                            value=[],
                            interactive=False,
                        )

                    # ---- 右侧面板: RAG 聊天 ----
                    with gr.Column(scale=7):
                        gr.Markdown("### 💬 智能论文 RAG 聊天")
                        chatbot = gr.Chatbot(height=500)
                        with gr.Row():
                            chat_input = gr.Textbox(
                                placeholder="向你的论文库提问...",
                                show_label=False,
                                scale=5,
                            )
                            btn_send = gr.Button(
                                "发送", variant="primary", scale=1
                            )
                        btn_clear = gr.Button("🗑️ 清空对话")

            # ================= Tab 2: 学习计划 =================
            with gr.TabItem("📅 学习计划"):
                with gr.Row():
                    with gr.Column(scale=6):
                        gr.Markdown("### 🗺 当前学习路线图")
                        plan_display = gr.Markdown("暂无学习计划")
                        btn_gen_plan = gr.Button(
                            "🪄 一键生成学习计划", variant="primary"
                        )

                    with gr.Column(scale=4):
                        gr.Markdown("### 🎯 任务追踪列表")
                        todo_checkboxes = gr.CheckboxGroup(
                            label="完成的任务项", choices=[]
                        )
                        btn_save_todo = gr.Button(
                            "💾 保存进度", variant="primary"
                        )

                        gr.Markdown("### ⚙️ 计划修改指令")
                        plan_cmd = gr.Textbox(
                            placeholder="例如: 把第三天内容缩减一半",
                            show_label=False,
                        )
                        btn_update_plan = gr.Button("修改计划")

            # ================= Tab 3: 测验评估 =================
            with gr.TabItem("📝 测验评估"):
                gr.Markdown("### 🧠 论文知识自测区")

                # -- 准备区 --
                with gr.Group(visible=True) as prepare_box:
                    quiz_mode_radio = gr.Radio(
                        choices=["闭卷测验", "边测边学"],
                        value="闭卷测验",
                        label="选择测验模式",
                    )
                    btn_start_quiz = gr.Button(
                        "🚀 开始测验", variant="primary"
                    )

                # -- 答题区 --
                with gr.Group(visible=False) as quiz_box:
                    quiz_display = gr.Markdown("加载中...")
                    quiz_answer_input = gr.Textbox(
                        label="请输入你的答案 (A/B/C/D):",
                        placeholder="A",
                    )
                    hint_display = gr.Markdown("", visible=False)
                    with gr.Row():
                        btn_submit_ans = gr.Button(
                            "✅ 提交答案", variant="primary"
                        )
                        btn_hint = gr.Button("💡 获取提示")
                        btn_skip = gr.Button("⏭️ 跳过")
                        btn_quit_quiz = gr.Button(
                            "🛑 退出测验", variant="stop"
                        )

                # -- 结果区 --
                with gr.Group(visible=False) as result_box:
                    quiz_result = gr.Markdown("测验结果")
                    btn_restart = gr.Button(
                        "🔄 重新开始测验", variant="primary"
                    )

            # ================= Tab 4: 学习看板 =================
            with gr.TabItem("📊 学习看板"):
                gr.Markdown("### 📊 学习进度与测验表现可视化")

                with gr.Row():
                    kpi_docs = gr.Number(
                        label="📚 已上传文献数", value=0, precision=0
                    )
                    kpi_chats = gr.Number(
                        label="💬 聊天互动轮数", value=0, precision=0
                    )
                    kpi_quiz_avg = gr.Number(
                        label="🎯 历史测验均分 (%)", value=0, precision=0
                    )
                    kpi_plan = gr.Textbox(
                        label="📋 学习计划进度",
                        value="0 / 0 (0%)",
                        interactive=False,
                    )

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 📈 自测成绩变动趋势")
                        quiz_trend_plot = gr.LinePlot(
                            x="时间",
                            y="得分率 (%)",
                            title="历史测试得分率曲线",
                            height=300,
                        )
                    with gr.Column():
                        gr.Markdown("#### 📊 测验模式表现对比")
                        quiz_mode_plot = gr.BarPlot(
                            x="测验模式",
                            y="平均得分率 (%)",
                            title="开卷 vs 闭卷均分对比",
                            height=300,
                        )

                btn_refresh_dash = gr.Button(
                    "🔄 刷新看板数据", variant="secondary"
                )

        # ==================== 事件绑定 ====================

        # 页面加载 → 初始化笔记本列表
        demo.load(fn=load_initial_data, outputs=[notebook_selector])

        # 创建笔记本
        btn_create_nb.click(
            create_notebook,
            inputs=[new_nb_name],
            outputs=[notebook_selector, nb_status, active_notebook],
        )

        # 选择笔记本 → 切换上下文
        notebook_selector.change(
            select_notebook,
            inputs=[notebook_selector],
            outputs=[active_notebook, docs_table, chatbot, plan_display],
        )

        # PDF 上传
        file_uploader.upload(
            upload_pdf,
            inputs=[file_uploader, active_notebook],
            outputs=[upload_status, docs_table],
        )

        # 聊天发送
        btn_send.click(
            send_message,
            inputs=[chat_input, chatbot, active_notebook],
            outputs=[chatbot, chat_input],
        )
        chat_input.submit(
            send_message,
            inputs=[chat_input, chatbot, active_notebook],
            outputs=[chatbot, chat_input],
        )
        btn_clear.click(lambda: ([], ""), outputs=[chatbot, chat_input])

        # 学习计划生成
        btn_gen_plan.click(
            generate_plan,
            inputs=[active_notebook],
            outputs=[plan_display],
        )
        btn_gen_plan.click(
            update_todo_checkboxes,
            inputs=[active_notebook],
            outputs=[todo_checkboxes],
        )

        # 学习计划修改
        btn_update_plan.click(
            update_plan_cmd,
            inputs=[plan_cmd, active_notebook],
            outputs=[plan_display],
        )
        btn_update_plan.click(
            update_todo_checkboxes,
            inputs=[active_notebook],
            outputs=[todo_checkboxes],
        )

        # TODO 进度保存
        btn_save_todo.click(
            save_todo_progress,
            inputs=[todo_checkboxes, active_notebook],
            outputs=[plan_display],
        )

        # 测验开始
        btn_start_quiz.click(
            start_quiz,
            inputs=[quiz_mode_radio, active_notebook],
            outputs=[
                quiz_display,
                quiz_state_store,
                prepare_box,
                quiz_box,
                result_box,
                hint_display,
            ],
        )

        # 提交答案
        btn_submit_ans.click(
            submit_answer,
            inputs=[
                quiz_answer_input,
                quiz_state_store,
                active_notebook,
                quiz_mode_radio,
            ],
            outputs=[
                quiz_display,
                quiz_state_store,
                prepare_box,
                quiz_box,
                result_box,
                quiz_answer_input,
                hint_display,
            ],
        )

        # 获取提示
        btn_hint.click(
            get_hint,
            inputs=[quiz_state_store, active_notebook, quiz_mode_radio],
            outputs=[hint_display, quiz_state_store],
        )

        # 跳过题目
        btn_skip.click(
            skip_question,
            inputs=[quiz_state_store, active_notebook, quiz_mode_radio],
            outputs=[
                quiz_display,
                quiz_state_store,
                prepare_box,
                quiz_box,
                result_box,
                hint_display,
            ],
        )

        # 退出测验
        btn_quit_quiz.click(
            lambda: (
                "已退出测验",
                {},
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
            ),
            outputs=[
                quiz_display,
                quiz_state_store,
                prepare_box,
                quiz_box,
                result_box,
            ],
        )

        # 重新开始测验
        btn_restart.click(
            lambda: (
                "",
                {},
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
            ),
            outputs=[
                quiz_display,
                quiz_state_store,
                prepare_box,
                quiz_box,
                result_box,
            ],
        )

        # 看板刷新
        btn_refresh_dash.click(
            refresh_dashboard,
            inputs=[active_notebook],
            outputs=[
                kpi_docs,
                kpi_chats,
                kpi_quiz_avg,
                kpi_plan,
                quiz_trend_plot,
                quiz_mode_plot,
            ],
        )

    return demo
