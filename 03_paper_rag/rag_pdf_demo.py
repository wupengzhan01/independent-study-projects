"""
rag_pdf_demo.py

功能：
1. 读取 PDF 文档
2. 将文本切分成 chunk
3. 使用 OpenAI Embedding API生成向量
4. 使用 FAISS 构建本地向量库，并保存到本地
5. 可直接加载向量库进行检索
6. 支持检索 top-k 文档 chunk，便于后续 RAG 问答

使用方式：
1. 通过环境变量设置 OpenAI API Key
2. 指定 PDF 文件路径
3. 运行脚本生成向量库
4. 使用 retrieve() 方法进行检索
"""

import PyPDF2
import faiss
import numpy as np
import os
# ==========================
# 1️⃣ 通过环境变量配置 API
from api_config import get_client, embedding_model, chat_model


# ==========================
# 2️⃣ 读取 PDF 文本
def read_pdf(pdf_path):
    """
    读取 PDF 文件所有页面文本
    :param pdf_path: PDF 文件路径
    :return: 文本字符串
    """
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# ==========================
# 3️⃣ 切分文本为 chunk
def split_text(text, chunk_size=500):
    """
    将长文本按固定字符数切分为多个 chunk
    :param text: 文本字符串
    :param chunk_size: 每个 chunk 字符数
    :return: chunk 列表
    """
    chunks = []
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks

# ==========================
# 4️⃣ 生成 embeddings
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
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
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

# ==========================
# 5️⃣ 构建 FAISS 向量索引
def build_faiss_index(embeddings):
    """
    构建 FAISS 向量索引
    :param embeddings: 文本向量
    :return: FAISS IndexFlatL2 对象
    """
    if embeddings.ndim != 2 or len(embeddings) == 0:
        raise ValueError("At least one embedding is required.")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# ==========================
# 6️⃣ 保存索引和 chunk
def save_index(index, chunks, index_path="pdf_index.faiss", chunks_path="chunks.npy"):
    """
    将向量索引和对应文本 chunk 保存到本地
    :param index: FAISS 索引
    :param chunks: 文本 chunk 列表
    :param index_path: FAISS 文件保存路径
    :param chunks_path: chunk 文件保存路径
    """
    faiss.write_index(index, index_path)
    np.save(chunks_path, np.array(chunks))

# ==========================
# 7️⃣ 读取索引和 chunk
def load_index(index_path="pdf_index.faiss", chunks_path="chunks.npy"):
    """
    从本地加载向量索引和 chunk
    :param index_path: FAISS 文件路径
    :param chunks_path: chunk 文件路径
    :return: index, chunks
    """
    index = faiss.read_index(index_path)
    chunks = np.load(chunks_path, allow_pickle=False).tolist()
    return index, chunks

# ==========================
# 8️⃣ 检索 top-k 文档
def retrieve(query, index, chunks, top_k=3):
    """
    检索最相关的 top-k 文本 chunk
    :param query: 用户问题
    :param index: FAISS 索引
    :param chunks: 文本 chunk 列表
    :param top_k: 返回 top-k 个 chunk
    :return: top-k chunk 列表
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    query_emb = get_client().embeddings.create(
        model=embedding_model(),
        input=query
    ).data[0].embedding

    D, I = index.search(np.array([query_emb]).astype("float32"), top_k)
    return [chunks[i] for i in I[0] if 0 <= i < len(chunks)]



# 10️⃣ 调用 GPT 生成回答
def generate_answer(query, top_chunks, model=None, max_tokens=500):
    """
    使用 GPT 根据检索到的 chunk 生成回答
    :param query: 用户问题
    :param top_chunks: 检索到的文本 chunk 列表
    :param model: GPT 模型
    :param max_tokens: 输出最大 token 数
    :return: GPT 回答文本
    """
    # 拼接上下文
    context = "\n".join(top_chunks)

    # 调用 GPT ChatCompletion
    resp = get_client().chat.completions.create(
        model=model or chat_model(),
        messages=[
            {"role": "system", "content": "你是一个专业的知识助手，根据给定文档回答问题。"},
            {"role": "user", "content": f"根据以下内容回答问题:\n{context}\n\n问题: {query}"}
        ],
        max_tokens=max_tokens
    )

    # 返回 GPT 回答
    return resp.choices[0].message.content

# ==========================
# 9️⃣ 使用示例
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Earlier single-PDF prototype using 500-character passages."
    )
    parser.add_argument("pdf_path")
    parser.add_argument("--index-dir", default="single_pdf_index")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--compare-direct", action="store_true")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild when using a different PDF or embedding model")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if not os.path.isfile(args.pdf_path):
        parser.error("The PDF file does not exist.")
    index_path = os.path.join(args.index_dir, "pdf_index.faiss")
    chunks_path = os.path.join(args.index_dir, "chunks.npy")
    try:
        os.makedirs(args.index_dir, exist_ok=True)
        if not args.rebuild and os.path.exists(index_path) and os.path.exists(chunks_path):
            index, chunks = load_index(index_path, chunks_path)
        else:
            text = read_pdf(args.pdf_path)
            chunks = split_text(text)
            if not chunks:
                raise ValueError("The PDF has no extractable text.")
            index = build_faiss_index(generate_embeddings(chunks))
            save_index(index, chunks, index_path, chunks_path)
        passages = retrieve(args.query, index, chunks, args.top_k)
        print(generate_answer(args.query, passages))
        if args.compare_direct:
            print("\nAnswer without retrieved passages")
            print(generate_answer(args.query, []))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
