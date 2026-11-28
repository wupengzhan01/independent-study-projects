# Single-PDF retrieval with one embedding request per chunk
# Source: rag_pdf_demo.py, editor snapshot O77c.py.
# Saved: 2025-09-06T02:08:44.768000+00:00.

import os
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

# ==========================
# 1️⃣ API configuration
from _historical_runtime import get_client, embedding_model, chat_model, require_opt_in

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
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])
    return chunks

# ==========================
# 4️⃣ 生成 embeddings
def generate_embeddings(chunks):
    """
    使用 OpenAI Embedding API 生成文本向量
    :param chunks: 文本 chunk 列表
    :return: numpy array embeddings
    """
    embeddings = []
    for chunk in chunks:
        resp = get_client().embeddings.create(
            model=embedding_model(),
            input=chunk
        )
        embeddings.append(resp.data[0].embedding)
    return np.array(embeddings).astype("float32")

# ==========================
# 5️⃣ 构建 FAISS 向量索引
def build_faiss_index(embeddings):
    """
    构建 FAISS 向量索引
    :param embeddings: 文本向量
    :return: FAISS IndexFlatL2 对象
    """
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
    query_emb = get_client().embeddings.create(
        model=embedding_model(),
        input=query
    ).data[0].embedding

    D, I = index.search(np.array([query_emb]).astype("float32"), top_k)
    return [chunks[i] for i in I[0]]

# ==========================
# 9️⃣ 使用示例
if __name__ == "__main__":
    require_opt_in()
    pdf_path = os.environ.get("RAG_EXPERIMENT_PDF", "synthetic_notes.pdf")  # 替换为你的 PDF 文件
    print("📄 读取 PDF...")
    text = read_pdf(pdf_path)

    print("✂️ 切分文本为 chunk...")
    chunks = split_text(text)

    print("🔗 生成 embeddings...")
    embeddings = generate_embeddings(chunks)

    print("🗂 构建 FAISS 索引...")
    index = build_faiss_index(embeddings)

    print("💾 保存索引和 chunk 到本地...")
    save_index(index, chunks)

    print("✅ 完成！可以直接加载索引进行检索。")

    # 测试检索
    query = "What is TDI?"
    print(f"🔍 检索问题: {query}")
    top_chunks = retrieve(query, index, chunks)
    print("Top retrieved chunks:", top_chunks)
