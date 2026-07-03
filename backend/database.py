# -*- coding: utf-8 -*-
import os
import sqlite3
import uuid
from datetime import datetime
from typing import List, Dict, Any

DB_PATH = "./data/db.sqlite3"

def init_sqlite_db():
    """初始化 SQLite 数据库及建表"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. 笔记本表
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS notebooks (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # 2. 文献表
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,        -- 文件唯一 ID (UUID)
        notebook_id TEXT NOT NULL,  -- 所属笔记本 ID
        filename TEXT NOT NULL,     -- 文件真实名称
        file_path TEXT NOT NULL,    -- 本地保存 of PDF 路径
        chunk_count INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
    )
    """)

    # 3. 对话历史表
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_messages (
        id TEXT PRIMARY KEY,        -- 消息唯一 ID (UUID)
        notebook_id TEXT NOT NULL,  -- 关联的笔记本 ID
        role TEXT NOT NULL,         -- "user" 或 "assistant"
        content TEXT NOT NULL,      -- 消息文本内容
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
    )
    """)

    # 4. 测验历史表
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS quiz_records (
        id TEXT PRIMARY KEY,        -- 测验记录唯一 ID (UUID)
        notebook_id TEXT NOT NULL,  -- 关联的笔记本 ID
        quiz_mode TEXT NOT NULL,    -- "closed_book" (闭卷) 或 "open_book" (开卷)
        total_score INTEGER NOT NULL,-- 测验得分
        max_score INTEGER NOT NULL,  -- 测验总分
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
    )
    """)

    # 5. 测验明细表
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS quiz_details (
        id TEXT PRIMARY KEY,        -- 明细唯一 ID (UUID)
        record_id TEXT NOT NULL,    -- 关联的测验记录 ID
        question_index INTEGER NOT NULL, -- 题号 (0-based)
        question_text TEXT NOT NULL,     -- 题目文本
        user_answer TEXT NOT NULL,       -- 用户回答
        is_correct INTEGER NOT NULL,     -- 是否正确 (0或1)
        score INTEGER NOT NULL,          -- 该题得分
        FOREIGN KEY(record_id) REFERENCES quiz_records(id) ON DELETE CASCADE
    )
    """)
    
    conn.commit()
    conn.close()

# 关系操作辅助方法
def add_notebook_to_db(name: str) -> str:
    """创建一个新的笔记本，生成 UUID 并返回该 ID"""
    nb_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO notebooks (id, name) VALUES (?, ?)", (nb_id, name))
    conn.commit()
    conn.close()
    return nb_id

def get_notebooks_list() -> List[tuple]:
    """获取所有笔记本列表，返回 (id, name) 元组列表"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name FROM notebooks ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_docs_in_notebook(notebook_id: str) -> List[tuple]:
    """获取某个笔记本中的所有文档，返回 (filename, chunk_count, created_at) 元组列表"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT filename, chunk_count, created_at FROM documents WHERE notebook_id = ?", (notebook_id,))
    rows = cursor.fetchall()
    conn.close()
    return rows

def save_uploaded_pdf(notebook_id: str, filename: str, file_path: str, chunk_count: int):
    """保存上传的 PDF 文档元数据"""
    doc_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO documents (id, notebook_id, filename, file_path, chunk_count) VALUES (?, ?, ?, ?, ?)",
        (doc_id, notebook_id, filename, file_path, chunk_count)
    )
    # 更新笔记本的 updated_at 时间
    cursor.execute(
        "UPDATE notebooks SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (notebook_id,)
    )
    conn.commit()
    conn.close()

# 对话消息存取
def save_chat_message(notebook_id: str, role: str, content: str):
    """保存一条聊天记录"""
    msg_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_messages (id, notebook_id, role, content) VALUES (?, ?, ?, ?)",
        (msg_id, notebook_id, role, content)
    )
    conn.commit()
    conn.close()

def get_chat_history(notebook_id: str) -> List[Dict[str, str]]:
    """获取某个笔记本的聊天记录"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT role, content FROM chat_messages WHERE notebook_id = ? ORDER BY created_at ASC", (notebook_id,))
    rows = cursor.fetchall()
    conn.close()
    return [{"role": r, "content": c} for r, c in rows]

# 测验记录存取
def save_quiz_record(notebook_id: str, quiz_mode: str, total_score: int, max_score: int, details: List[Dict[str, Any]]):
    """保存测验得分总表和明细"""
    record_id = str(uuid.uuid4())
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # 写入主表
    cursor.execute(
        "INSERT INTO quiz_records (id, notebook_id, quiz_mode, total_score, max_score) VALUES (?, ?, ?, ?, ?)",
        (record_id, notebook_id, quiz_mode, total_score, max_score)
    )
    # 写入明细表
    for idx, detail in enumerate(details):
        detail_id = str(uuid.uuid4())
        cursor.execute(
            "INSERT INTO quiz_details (id, record_id, question_index, question_text, user_answer, is_correct, score) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (detail_id, record_id, idx, detail["question_text"], detail["user_answer"], 1 if detail["is_correct"] else 0, detail["score"])
        )
    conn.commit()
    conn.close()

# 数据分析看板专属查询方法
def get_quiz_trends(notebook_id: str) -> List[tuple]:
    """获取自测得分率趋势"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT created_at, (CAST(total_score AS REAL) / max_score) * 100 as rate FROM quiz_records WHERE notebook_id = ? ORDER BY created_at ASC",
        (notebook_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_quiz_mode_averages(notebook_id: str) -> List[tuple]:
    """获取不同测验模式的平均分对比"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT quiz_mode, AVG((CAST(total_score AS REAL) / max_score) * 100) as avg_rate FROM quiz_records WHERE notebook_id = ? GROUP BY quiz_mode",
        (notebook_id,)
    )
    rows = cursor.fetchall()
    conn.close()
    return rows

def delete_document_from_db(doc_id: str):
    """删除一个文献记录"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()

def delete_notebook_from_db(notebook_id: str):
    """删除笔记本及其全部关联数据"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM quiz_records WHERE notebook_id = ?", (notebook_id,))
    cursor.execute("DELETE FROM chat_messages WHERE notebook_id = ?", (notebook_id,))
    cursor.execute("DELETE FROM documents WHERE notebook_id = ?", (notebook_id,))
    cursor.execute("DELETE FROM notebooks WHERE id = ?", (notebook_id,))
    conn.commit()
    conn.close()
