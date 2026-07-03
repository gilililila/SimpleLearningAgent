from backend.llm.siliconflow import SiliconFlowClient


def rerank_results(
    client: SiliconFlowClient,
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """对检索候选结果进行重排，返回 top_k 个最相关的结果"""
    if not candidates:
        return []

    documents = [c["text"] for c in candidates]
    reranked = client.rerank(query=query, documents=documents, top_k=top_k)

    results = []
    for item in reranked:
        idx = item["index"]
        results.append(
            {
                **candidates[idx],
                "rerank_score": item.get("relevance_score", 0),
            }
        )
    return results
