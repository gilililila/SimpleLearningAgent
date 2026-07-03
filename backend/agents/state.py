from typing import TypedDict, List, Dict, Any, Literal


class QuizState(TypedDict):
    questions: List[Dict[str, Any]]  # 生成的测试题目
    current_index: int               # 当前回答第几题
    answers: List[str]               # 用户答卷
    scores: List[int]                # 单题得分 (0或1)
    hints_used: int                  # 当前题已用提示次数 (最多2次)


class AgentState(TypedDict):
    notebook_id: str
    mode: Literal["chat", "quiz"]
    user_message: str
    chat_history: List[Dict[str, str]]
    learning_plan: str               # 学习计划 Markdown 全文
    quiz_mode: Literal["closed_book", "open_book"]
    quiz_state: QuizState
    quiz_summary: str
    response: str                    # 模型输出内容
