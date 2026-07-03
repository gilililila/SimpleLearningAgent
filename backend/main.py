# -*- coding: utf-8 -*-
"""
FastAPI 应用定义。
实际启动入口在根目录的 run.py。
"""
from fastapi import FastAPI

app = FastAPI(title="LearningAgent Service")

@app.get("/health")
async def health():
    return {"status": "ok"}