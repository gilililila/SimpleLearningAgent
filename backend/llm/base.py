from abc import ABC, abstractmethod
from typing import AsyncIterator

class BaseLLM(ABC):
    @abstractmethod
    async def chat(self, message: list[dict], **kwargs) -> str:
        ...
    
    @abstractmethod
    async def chat_stream(self, message: list[dict], **kwargs) -> AsyncIterator[str]:
        ...