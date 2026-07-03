import requests
from typing import AsyncIterator, List, Dict, Any
from openai import AsyncOpenAI
from backend.config import settings


class SiliconFlowClient:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.siliconflow_base_url,
            api_key=settings.siliconflow_api_key,
        )
        self.headers = {
            "Authorization": f"Bearer {settings.siliconflow_api_key}",
            "Content-Type": "application/json",
        }

    async def chat(
        self, messages: List[Dict[str, str]], stream: bool = False, **kwargs
    ) -> Any:
        """对话接口 (支持流式/非流式)"""
        if stream:
            return await self.client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                stream=True,
                **kwargs,
            )
        else:
            response = await self.client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                stream=False,
                **kwargs,
            )
            return response.choices[0].message.content

    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Embedding 接口 (BGE-M3, 1024 维)"""
        response = await self.client.embeddings.create(
            model=settings.embedding_model, input=texts
        )
        return [data.embedding for data in response.data]

    def rerank(
        self, query: str, documents: List[str], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """重排接口 (同步调用 SiliconFlow Rerank API)"""
        url = f"{settings.siliconflow_base_url}/rerank"
        payload = {
            "model": settings.rerank_model,
            "query": query,
            "documents": documents,
            "top_n": top_k,
        }
        response = requests.post(url, json=payload, headers=self.headers)
        response.raise_for_status()
        return response.json().get("results", [])
