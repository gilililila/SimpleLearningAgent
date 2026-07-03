from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    siliconflow_api_key: str = ""
    llm_model: str = "Qwen/Qwen3-8B"
    embedding_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()