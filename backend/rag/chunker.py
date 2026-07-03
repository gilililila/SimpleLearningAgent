def slide_chunking(
    text: str, source_title: str, chunk_size: int = 800, overlap: int = 150
) -> list[dict]:
    """固定大小加重叠滑动窗口分块"""
    chunks = []
    text_len = len(text)
    start = 0
    idx = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(
                {
                    "id": f"{source_title}_{idx}",
                    "text": chunk_text,
                    "source_title": source_title,
                    "chunk_index": idx,
                }
            )
            idx += 1
        start += chunk_size - overlap
    return chunks
