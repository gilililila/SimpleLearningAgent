# -*- coding: utf-8 -*-
import uvicorn
from fastapi import FastAPI
import gradio as gr
from frontend.app import build_ui
from backend.database import init_sqlite_db

# 1. 初始化 SQLite 数据库
init_sqlite_db()

# 2. 创建 FastAPI 实例
app = FastAPI(title="LearningAgent Service")

@app.get("/health")
async def health():
    return {"status": "ok"}

# 3. 构造 Gradio 界面
demo = build_ui()

# 4. 将 Gradio 挂载到 FastAPI 上
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    print("[LearningAgent] Server is starting...")
    print("[LearningAgent] Please visit http://127.0.0.1:8000 in your browser.")
    uvicorn.run(app, host="127.0.0.1", port=8000)
