# Batching requests in groups of 30
# Source: rag_pdf_demo.py, editor snapshot eDeI.py.
# Saved: 2025-09-06T02:15:49.189000+00:00.

from _historical_runtime import get_client, embedding_model


def generate_embeddings(chunks, batch_size=30):
    """
    使用 OpenAI Embedding API 分批生成文本向量
    :param chunks: 文本 chunk 列表
    :param batch_size: 每批处理的 chunk 数量
    :return: numpy array embeddings
    """
    import numpy as np

    all_embeddings = []

    # 按 batch_size 分批处理
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]

        # 批量调用 OpenAI Embedding API
        resp = get_client().embeddings.create(
            model=embedding_model(),
            input=batch_chunks
        )

        # 每个 chunk 对应一个 embedding
        all_embeddings.extend([item.embedding for item in resp.data])

    return np.array(all_embeddings).astype("float32")
