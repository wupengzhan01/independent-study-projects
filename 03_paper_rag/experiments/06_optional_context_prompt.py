# One function for retrieved-context and direct answers
# Source: BatchPDF_RAG_Demo.py, editor snapshot SEZF.py.
# Saved: 2025-09-06T03:07:35.618000+00:00.

from _historical_runtime import get_client, chat_model


def generate_answer(query, top_chunks=None, model=None, max_tokens=500):
    """
    使用 GPT 生成回答：
    1. 如果 top_chunks 不为空，根据检索到的 chunk 生成回答（RAG）
    2. 如果 top_chunks 为空，直接回答问题（普通问答）
    
    :param query: 用户问题
    :param top_chunks: 检索到的文本 chunk 列表
    :param model: GPT 模型
    :param max_tokens: 输出最大 token 数
    :return: GPT 回答文本
    """
    # 拼接上下文
    if top_chunks:
        context = "\n".join(top_chunks)
        user_content = f"根据以下内容回答问题:\n{context}\n\n问题: {query}"
    else:
        user_content = query  # 没有检索结果，直接问 GPT

    # 调用 GPT ChatCompletion
    resp = get_client().chat.completions.create(
        model=model or chat_model(),
        messages=[
            {"role": "system", "content": "你是一个专业的知识助手。"},
            {"role": "user", "content": user_content}
        ],
        max_tokens=max_tokens
    )

    # 返回 GPT 回答
    return resp.choices[0].message.content
