import os
import json
from backend.llm.siliconflow import SiliconFlowClient
from backend.rag.store import LanceDBStore
from backend.rag.reranker import rerank_results
from backend.database import save_chat_message, get_chat_history
from backend.agents.state import AgentState

llm_client = SiliconFlowClient()
vector_store = LanceDBStore()


async def chat_node(state: AgentState) -> dict:
    """RAG 对话节点：检索 + Rerank + LLM 生成"""
    notebook_id = state["notebook_id"]
    user_message = state["user_message"]

    # 1. 向量检索
    query_vector = (await llm_client.embed([user_message]))[0]
    candidates = vector_store.search_candidates(notebook_id, query_vector, limit=20)

    # 2. Rerank
    if candidates:
        top_chunks = rerank_results(llm_client, user_message, candidates, top_k=5)
    else:
        top_chunks = []

    # 3. 构造上下文
    if top_chunks:
        context_parts = []
        for i, chunk in enumerate(top_chunks):
            context_parts.append(f"[来源 {i+1}: {chunk.get('source_title', '未知')}]\n{chunk['text']}")
        context = "\n\n---\n\n".join(context_parts)
        system_prompt = f"""你是一个专业的学习助手。请基于以下参考资料回答用户的问题。

参考资料：
{context}

回答要求：
1. 基于参考资料回答，如果资料中没有相关信息，请明确说明
2. 在回答中引用来源，使用 [来源 X] 的格式
3. 使用清晰、易懂的语言
4. 如果涉及专业概念，请提供简要解释"""
    else:
        system_prompt = "你是一个专业的学习助手。当前笔记本中没有上传文档，请提醒用户先上传 PDF 论文后再进行提问。"

    # 4. 构建消息列表
    messages = [{"role": "system", "content": system_prompt}]
    for msg in state.get("chat_history", [])[-10:]:  # 最近 10 轮
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    # 5. 调用 LLM
    answer = await llm_client.chat(messages)

    # 6. 保存到数据库
    save_chat_message(notebook_id, "user", user_message)
    save_chat_message(notebook_id, "assistant", answer)

    return {"response": answer}


async def plan_update_node(state: AgentState) -> dict:
    """学习计划生成/修改节点"""
    notebook_id = state["notebook_id"]
    user_message = state["user_message"]

    # 读取现有计划
    plan_path = f"./data/notebooks/{notebook_id}/plan-current.md"
    existing_plan = ""
    if os.path.exists(plan_path):
        with open(plan_path, "r", encoding="utf-8") as f:
            existing_plan = f.read()

    # 检索文档内容作为背景
    query = user_message.replace("/plan", "").strip() or "main contribution key findings methodology summary overview"
    query_vector = (await llm_client.embed([query]))[0]
    candidates = vector_store.search_candidates(notebook_id, query_vector, limit=10)

    doc_context = "\n\n".join([c["text"] for c in candidates]) if candidates else "暂无文档内容"

    if existing_plan:
        # 修改现有计划
        prompt = f"""你是一个学习规划助手。用户希望修改现有的学习计划。

当前学习计划：
{existing_plan}

论文资料内容摘要：
{doc_context}

用户指令：{user_message}

请根据用户的指令修改学习计划，输出完整的新计划 Markdown。
计划格式要求：
1. 使用 Markdown 格式
2. 按天/阶段组织
3. 每个任务用 `- [ ]` 标记（未完成）或 `- [x]`（已完成）
4. 包含学习目标、关键概念、预计时间
5. 保留已完成任务的状态"""
    else:
        # 生成新计划
        prompt = f"""你是一个学习规划助手。请基于以下论文资料内容，生成一份结构化的学习计划。

论文资料内容：
{doc_context}

请生成 Markdown 格式的学习计划，格式要求：
1. 标题和概述
2. 按天/阶段组织学习内容
3. 每个任务用 `- [ ]` 标记
4. 包含学习目标、关键概念、预计时间
5. 合理安排难度递进"""

    messages = [{"role": "user", "content": prompt}]
    plan_content = await llm_client.chat(messages)

    # 保存计划到文件
    os.makedirs(os.path.dirname(plan_path), exist_ok=True)
    with open(plan_path, "w", encoding="utf-8") as f:
        f.write(plan_content)

    save_chat_message(notebook_id, "user", user_message)
    save_chat_message(notebook_id, "assistant", f"学习计划已更新。\n\n{plan_content}")

    return {"response": plan_content, "learning_plan": plan_content}


async def quiz_node(state: AgentState) -> dict:
    """测验节点：处理测验的生成、答题、评分全流程"""
    notebook_id = state["notebook_id"]
    user_message = state["user_message"]
    quiz_state = state.get("quiz_state", {})
    quiz_mode = state.get("quiz_mode", "closed_book")

    questions = quiz_state.get("questions", [])
    current_index = quiz_state.get("current_index", 0)
    answers = quiz_state.get("answers", [])
    scores = quiz_state.get("scores", [])
    hints_used = quiz_state.get("hints_used", 0)

    # === 生成题目 (questions 为空时) ===
    if not questions:
        # 根据学习计划进度检索相关内容
        plan_path = f"./data/notebooks/{notebook_id}/plan-current.md"
        query = "key concepts important definitions main findings"

        if os.path.exists(plan_path):
            with open(plan_path, "r", encoding="utf-8") as f:
                plan_content = f.read()
            # 提取已完成的任务作为检索 query
            completed = [
                line.strip().replace("- [x]", "").strip()
                for line in plan_content.split("\n")
                if "- [x]" in line
            ]
            if completed:
                query = " ".join(completed[-5:])

        query_vector = (await llm_client.embed([query]))[0]
        candidates = vector_store.search_candidates(notebook_id, query_vector, limit=10)
        doc_context = "\n\n".join([c["text"] for c in candidates]) if candidates else "暂无内容"

        gen_prompt = f"""基于以下学习资料，生成 5 道单选测试题。

资料内容：
{doc_context}

请严格按照以下 JSON 格式输出（不要添加任何其他文字）：
[
    {{
        "id": 1,
        "question": "题目内容",
        "options": ["A. 选项1", "B. 选项2", "C. 选项3", "D. 选项4"],
        "correct_answer": "A",
        "explanation": "解析说明"
    }}
]

要求：题目覆盖重点、难度适中、选项有区分度。只返回 JSON 数组。"""

        raw = await llm_client.chat([{"role": "user", "content": gen_prompt}])

        try:
            content = raw
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            questions = json.loads(content.strip())
        except (json.JSONDecodeError, IndexError):
            questions = []

        if not questions:
            return {
                "response": "❌ 题目生成失败，请重试。",
                "quiz_state": quiz_state,
            }

        # 返回第一道题
        q = questions[0]
        display = f"### 📝 测验开始！（共 {len(questions)} 题）\n\n"
        display += f"**第 1 题：** {q['question']}\n\n"
        for opt in q.get("options", []):
            display += f"- {opt}\n"

        new_quiz_state = {
            "questions": questions,
            "current_index": 0,
            "answers": [],
            "scores": [],
            "hints_used": 0,
        }
        return {"response": display, "quiz_state": new_quiz_state, "mode": "quiz"}

    # === 获取提示 ===
    if user_message.strip() == "__HINT__":
        if quiz_mode != "open_book":
            return {"response": "❌ 闭卷模式不允许获取提示。", "quiz_state": quiz_state}
        if hints_used >= 2:
            return {"response": "⚠️ 本题提示次数已用完（最多2次）。", "quiz_state": quiz_state}

        q = questions[current_index]
        hint_prompt = f"请为以下题目给出一个不直接透露答案的提示：\n题目：{q['question']}\n选项：{', '.join(q.get('options', []))}"
        hint = await llm_client.chat([{"role": "user", "content": hint_prompt}])

        quiz_state["hints_used"] = hints_used + 1
        return {"response": f"💡 提示 ({hints_used + 1}/2)：{hint}", "quiz_state": quiz_state}

    # === 跳过本题 ===
    if user_message.strip() == "__SKIP__":
        answers.append("跳过")
        scores.append(0)
        current_index += 1

        if current_index >= len(questions):
            return _finish_quiz(state, questions, answers, scores)

        q = questions[current_index]
        display = f"⏭️ 已跳过。\n\n**第 {current_index + 1} / {len(questions)} 题：** {q['question']}\n\n"
        for opt in q.get("options", []):
            display += f"- {opt}\n"

        quiz_state.update({"current_index": current_index, "answers": answers, "scores": scores, "hints_used": 0})
        return {"response": display, "quiz_state": quiz_state}

    # === 提交答案 ===
    user_answer = user_message.strip().upper()
    q = questions[current_index]
    correct = q.get("correct_answer", "").strip().upper()
    is_correct = user_answer == correct

    answers.append(user_answer)
    scores.append(1 if is_correct else 0)
    current_index += 1

    feedback = "✅ 正确！" if is_correct else f"❌ 错误。正确答案是 **{correct}**。\n📖 解析：{q.get('explanation', '')}"

    if current_index >= len(questions):
        summary = _finish_quiz(state, questions, answers, scores)
        summary["response"] = feedback + "\n\n" + summary["response"]
        return summary

    next_q = questions[current_index]
    display = f"{feedback}\n\n---\n\n**第 {current_index + 1} / {len(questions)} 题：** {next_q['question']}\n\n"
    for opt in next_q.get("options", []):
        display += f"- {opt}\n"

    quiz_state.update({"current_index": current_index, "answers": answers, "scores": scores, "hints_used": 0})
    return {"response": display, "quiz_state": quiz_state}


def _finish_quiz(state: dict, questions: list, answers: list, scores: list) -> dict:
    """测验结束，生成总结"""
    from backend.database import save_quiz_record

    notebook_id = state["notebook_id"]
    quiz_mode = state.get("quiz_mode", "closed_book")
    total = sum(scores)
    max_score = len(questions)

    # 构建明细
    details = []
    for i, (q, a, s) in enumerate(zip(questions, answers, scores)):
        details.append({
            "question_text": q["question"],
            "user_answer": a,
            "is_correct": s == 1,
            "score": s,
        })

    save_quiz_record(notebook_id, quiz_mode, total, max_score, details)

    # 生成总结
    pct = (total / max_score * 100) if max_score > 0 else 0
    summary = f"## 🏆 测验完成！\n\n"
    summary += f"**得分：{total} / {max_score}（{pct:.0f}%）**\n\n"

    for i, (q, a, s) in enumerate(zip(questions, answers, scores)):
        icon = "✅" if s == 1 else "❌"
        summary += f"{icon} **题目 {i+1}**: {q['question']}\n"
        summary += f"   你的答案: {a} | 正确答案: {q.get('correct_answer', '?')}\n\n"

    return {
        "response": summary,
        "mode": "chat",
        "quiz_state": {"questions": [], "current_index": 0, "answers": [], "scores": [], "hints_used": 0},
        "quiz_summary": summary,
    }
