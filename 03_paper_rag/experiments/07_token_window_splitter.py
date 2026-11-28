# Switching from character windows to token windows
# Source: BatchPDF_RAG_Demo.py, editor snapshot IJLA.py.
# Saved: 2025-09-06T03:15:31.121000+00:00.

import tiktoken


def split_text(text, max_tokens=500, model_name="gpt-3.5-turbo"):
    """
    将长文本按 token 数切分为多个 chunk
    :param text: 文本字符串
    :param max_tokens: 每个 chunk 最大 token 数
    :param model_name: 模型名称，用于选择 tokenizer
    :return: chunk 列表
    """
    # 获取 tokenizer
    enc = tiktoken.encoding_for_model(model_name)
    tokens = enc.encode(text)

    chunks = []
    for i in range(0, len(tokens), max_tokens):
        token_chunk = tokens[i:i + max_tokens]
        chunk_text = enc.decode(token_chunk)
        chunks.append(chunk_text)

    return chunks
