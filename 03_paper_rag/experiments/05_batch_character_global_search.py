# Directory indexing, character windows and unfiltered global ranking
# Source: BatchPDF_RAG_Demo.py, editor snapshot RseW.py.
# Saved: 2025-09-06T02:48:02.537000+00:00.

"""
BatchPDF_RAG_Demo.py

📚 功能：
1. 批量处理 PDF 文献目录：
   - 对每个 PDF 切分文本为 chunk
   - 调用 OpenAI Embedding API 生成向量
   - 构建 FAISS 索引并保存到本地
2. 增量更新：
   - 已处理过的 PDF（索引和 chunk 已保存）下次启动直接加载
   - 未处理 PDF 自动生成索引并更新本地库
3. 支持检索 top-k 文本 chunk 并调用 GPT 生成回答（RAG 流程）
4. 支持代理和 API Key 配置
"""

import os
import glob
import numpy as np
import PyPDF2
import faiss

# ==========================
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
# 4️⃣ 分批生成 embeddings
def generate_embeddings(chunks, batch_size=30):
    """
    使用 OpenAI Embedding API 分批生成文本向量
    :param chunks: 文本 chunk 列表
    :param batch_size: 每批处理的 chunk 数量
    :return: numpy array embeddings
    """
    all_embeddings = []

    # 按 batch_size 分批处理，保证大文本稳定性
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
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# ==========================
# 6️⃣ 保存索引和 chunk 到本地
def save_index(index, chunks, index_path, chunks_path):
    """
    保存 FAISS 索引和对应文本 chunk
    :param index: FAISS 索引
    :param chunks: 文本 chunk 列表
    :param index_path: FAISS 文件路径
    :param chunks_path: chunk 文件路径
    """
    faiss.write_index(index, index_path)
    np.save(chunks_path, np.array(chunks))

# ==========================
# 7️⃣ 读取索引和 chunk
def load_index(index_path, chunks_path):
    """
    从本地加载 FAISS 索引和 chunk
    :param index_path: FAISS 文件路径
    :param chunks_path: chunk 文件路径
    :return: index, chunks
    """
    index = faiss.read_index(index_path)
    chunks = np.load(chunks_path, allow_pickle=False).tolist()
    return index, chunks

# ==========================
# 8️⃣ 检索 top-k 文本 chunk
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
# 10️⃣ GPT 生成回答（RAG）
def generate_answer(query, top_chunks, model=None, max_tokens=500):
    """
    使用 GPT 根据检索到的 chunk 生成回答
    :param query: 用户问题
    :param top_chunks: 检索到的文本 chunk 列表
    :param model: GPT 模型
    :param max_tokens: 输出最大 token 数
    :return: GPT 回答文本
    """
    context = "\n".join(top_chunks)
    resp = get_client().chat.completions.create(
        model=model or chat_model(),
        messages=[
            {"role": "system", "content": "你是一个专业的知识助手，根据给定文档回答问题。"},
            {"role": "user", "content": f"根据以下内容回答问题:\n{context}\n\n问题: {query}"}
        ],
        max_tokens=max_tokens
    )
    return resp.choices[0].message.content

# ==========================

# 批量处理 PDF 文献目录（增量更新）
def process_pdf_directory(pdf_dir, index_dir="index_dir"):
    """
    批量处理 PDF 文件：
    1. 检查本地已有索引和 chunk
    2. 未处理 PDF 则生成 embeddings + FAISS + 保存
    3. 仅输出处理信息，不返回大对象，节省内存
    """
    if not os.path.exists(index_dir):
        os.makedirs(index_dir)

    pdf_files = glob.glob(os.path.join(pdf_dir, "*.pdf"))

    # 记录已处理文件
    processed_files_path = os.path.join(index_dir, "processed_files.txt")
    if os.path.exists(processed_files_path):
        with open(processed_files_path, "r") as f:
            processed_files = set(line.strip() for line in f.readlines())
    else:
        processed_files = set()

    for pdf_path in pdf_files:
        pdf_name = os.path.basename(pdf_path)
        index_path = os.path.join(index_dir, f"{pdf_name}.faiss")
        chunks_path = os.path.join(index_dir, f"{pdf_name}_chunks.npy")

        if pdf_name in processed_files and os.path.exists(index_path) and os.path.exists(chunks_path):
            print(f"📂 {pdf_name} 已处理，跳过...")
            continue

        print(f"📄 正在处理 PDF: {pdf_name} ...")
        text = read_pdf(pdf_path)
        chunks = split_text(text)
        embeddings = generate_embeddings(chunks)
        index = build_faiss_index(embeddings)
        save_index(index, chunks, index_path, chunks_path)

        processed_files.add(pdf_name)
        print(f"✅ {pdf_name} 处理完成，索引已保存。\n")

    # 更新 processed_files 记录
    with open(processed_files_path, "w") as f:
        f.write("\n".join(processed_files))

    print(f"📌 本次处理完成，共 {len(processed_files)} 个 PDF 已处理并保存索引。")



# ==========================
# 遍历目录索引检索 top-k，并显示匹配文件
def retrieve_from_directory(query, index_dir="index_dir", top_k=3):
    """
    遍历目录中所有 PDF 索引，检索最相关 top-k chunk
    :param query: 用户问题
    :param index_dir: 索引目录
    :param top_k: 返回总 top-k 个 chunk
    :return: top-k chunk 列表
    """
    faiss_files = glob.glob(os.path.join(index_dir, "*.faiss"))
    all_results = []

    # 生成 query embedding
    query_emb = get_client().embeddings.create(
        model=embedding_model(),
        input=query
    ).data[0].embedding
    query_emb = np.array([query_emb]).astype("float32")

    for index_path in faiss_files:
        pdf_name = os.path.basename(index_path).replace(".faiss", "")
        chunks_path = index_path.replace(".faiss", "_chunks.npy")
        if not os.path.exists(chunks_path):
            continue

        # 加载 index 和 chunks
        index, chunks = load_index(index_path, chunks_path)
        D, I = index.search(query_emb, top_k)

        # 如果该 PDF 有匹配 chunk，输出文件名
        if np.min(D) < 1e6:  # FAISS L2 距离有限，则认为有匹配
            print(f"🔍 当前匹配文献: {pdf_name}")

        for dist, idx in zip(D[0], I[0]):
            all_results.append((dist, chunks[idx]))

    # 按距离排序，取总 top_k
    all_results.sort(key=lambda x: x[0])
    top_chunks = [chunk for _, chunk in all_results[:top_k]]
    return top_chunks

# ==========================
# 9️⃣ 使用示例
if __name__ == "__main__":
    require_opt_in()
    pdf_dir = os.environ.get("RAG_EXPERIMENT_PDF_DIR", "./pdfs")        # PDF 文献目录
    index_dir = "./index_dir" # 保存索引和 chunk 的目录

    print("📚 批量处理 PDF 文献（增量更新）...")
    process_pdf_directory(pdf_dir, index_dir=index_dir)
    print("✅ 所有 PDF 文献索引准备完成！\n")

    # 测试检索
    query = "What is TDI?"
    print(f"🔍 检索问题: {query}")

    # 遍历目录索引检索 top-k chunk
    top_chunks = retrieve_from_directory(query, index_dir=index_dir, top_k=5)


    answer = generate_answer(query, top_chunks)
    print("GPT 回答:", answer)
