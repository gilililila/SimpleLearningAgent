# -*- coding: utf-8 -*-
import os
import aiosqlite
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from backend.agents.state import AgentState
from backend.agents.nodes import chat_node, quiz_node, plan_update_node

# 确保数据目录存在
os.makedirs("./data", exist_ok=True)


def mode_router(state: AgentState) -> str:
    """第一层路由：基于模式分流"""
    if state.get("mode") == "quiz":
        return "quiz_branch"

    msg = state.get("user_message", "").strip()
    if msg.startswith("/plan"):
        return "plan_branch"

    return "chat_branch"


def build_graph(memory):
    """构建并编译 LangGraph 工作流"""
    workflow = StateGraph(AgentState)

    # 注册节点
    workflow.add_node("chat_node", chat_node)
    workflow.add_node("quiz_node", quiz_node)
    workflow.add_node("plan_node", plan_update_node)

    # 条件路由
    workflow.add_conditional_edges(
        START,
        mode_router,
        {
            "chat_branch": "chat_node",
            "quiz_branch": "quiz_node",
            "plan_branch": "plan_node",
        },
    )

    workflow.add_edge("chat_node", END)
    workflow.add_edge("quiz_node", END)
    workflow.add_edge("plan_node", END)

    return workflow.compile(checkpointer=memory)


_app_graph = None
_conn = None


async def get_app_graph():
    global _app_graph, _conn
    if _app_graph is None:
        _conn = await aiosqlite.connect("./data/db.sqlite3", check_same_thread=False)
        memory = AsyncSqliteSaver(_conn)
        # Ensure we run setup (creates checkpoints/writes tables in sqlite if they don't exist)
        await memory.setup()
        _app_graph = build_graph(memory)
    return _app_graph
