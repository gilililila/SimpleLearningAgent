# -*- coding: utf-8 -*-
"""
LearningAgent 入口重定向到 run.py
"""
import uvicorn
from run import app

if __name__ == "__main__":
    print("[LearningAgent] Server is starting...")
    print("[LearningAgent] Please visit http://127.0.0.1:8000 in your browser.")
    uvicorn.run(app, host="127.0.0.1", port=8000)
