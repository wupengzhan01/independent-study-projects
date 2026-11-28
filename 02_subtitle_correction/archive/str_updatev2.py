"""Earlier paired-excerpt experiment. Call process_in_chunks with an explicit client."""
import os
import re
import difflib

def read_word(path):
    import docx
    doc = docx.Document(path)
    text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    return text

def read_srt(path):
    segments = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().isdigit():
            idx = int(lines[i].strip())
            time_line = lines[i+1].strip()
            start, end = time_line.split(" --> ")
            text_lines = []
            j = i + 2
            while j < len(lines) and lines[j].strip() != "":
                text_lines.append(lines[j].strip())
                j += 1
            text = "".join(text_lines)
            segments.append({"index": idx, "start": start, "end": end, "text": text})
            i = j
        else:
            i += 1
    return segments

def write_srt(path, segments):
    with open(path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(f"{seg['index']}\n")
            f.write(f"{seg['start']} --> {seg['end']}\n")
            f.write(f"{seg['text']}\n\n")

def write_report(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def split_subtitle_text(text):
    """
    将 GPT 返回的字幕文本切分成列表：
    - 按中英文标点和换行切分
    - 去掉空行
    - 保留句子+标点
    """
    # 按中英文标点和换行拆分，保留标点
    sentences = re.split(r'([。！？；\n.!?;])', text)
    
    merged = []
    for i in range(0, len(sentences)-1, 2):
        sentence = sentences[i].strip() + sentences[i+1].strip()
        if sentence:
            merged.append(sentence)
    
    # 如果最后一条单独的没有匹配标点，也加上
    if len(sentences) % 2 != 0 and sentences[-1].strip():
        merged.append(sentences[-1].strip())

    return merged

def split_by_punctuation(text, max_chars=1500):
    """按标点切分，再合并"""
    sentences = re.split(r'([。！？；\n.!?;])', text)

    merged = []
    for i in range(0, len(sentences)-1, 2):
        merged.append(sentences[i].strip() + sentences[i+1].strip())

    chunks = []
    cur, length = [], 0
    for sent in merged:
        if length + len(sent) > max_chars and cur:
            chunks.append("".join(cur))
            cur, length = [], 0
        cur.append(sent)
        length += len(sent)
    if cur:
        chunks.append("".join(cur))
    return chunks

def align_chunks(srt_text, word_text, factor=2):
    """让 word_chunk 至少比 srt_chunk 大"""
    srt_lines = srt_text.split("\n")

    # 合并字幕行
    srt_chunks, cur, length = [], [], 0
    for line in srt_lines:
        if length + len(line) > 800 and cur:
            srt_chunks.append("\n".join(cur))
            cur, length = [], 0
        cur.append(line)
        length += len(line)
    if cur:
        srt_chunks.append("\n".join(cur))

    # Word 切分
    word_sentences = split_by_punctuation(word_text, max_chars=300)

    # 分配 Word 块
    word_chunks, i = [], 0
    for srt_chunk in srt_chunks:
        target_len = len(srt_chunk) * factor
        cur, length = [], 0
        while i < len(word_sentences) and length < target_len:
            cur.append(word_sentences[i])
            length += len(word_sentences[i])
            i += 1
        word_chunks.append("".join(cur))

    return srt_chunks, word_chunks

def compare_texts(ortext, gpttext, save_prefix="subtitle_diff"):
    """
    对比两个去标点换行的文本，输出字符级差异。
    
    参数：
        ortext: 原始文本（字符串）
        gpttext: GPT 优化文本（字符串）
        save_prefix: 保存文件前缀
    
    返回：
        diff_list: 每条差异字典列表
    """
    # 保存原文和GPT文本
    with open(f"{save_prefix}_original.txt", "w", encoding="utf-8") as f:
        f.write(ortext)
    with open(f"{save_prefix}_gpt.txt", "w", encoding="utf-8") as f:
        f.write(gpttext)
    
    # 生成字符级差异
    diff = list(difflib.ndiff(ortext, gpttext))
    diff_list = []

    idx_orig = 0
    idx_gpt = 0

    for d in diff:
        code, char = d[0], d[2]
        if code == " ":
            idx_orig += 1
            idx_gpt += 1
        elif code == "-":
            # 原文有，GPT没有
            diff_list.append({
                "pos_orig": idx_orig,
                "char_orig": char,
                "pos_gpt": idx_gpt,
                "char_gpt": "",
                "type": "removed"
            })
            idx_orig += 1
        elif code == "+":
            # GPT新增或修改
            diff_list.append({
                "pos_orig": idx_orig,
                "char_orig": "",
                "pos_gpt": idx_gpt,
                "char_gpt": char,
                "type": "added"
            })
            idx_gpt += 1
    
    # 保存差异报告
    with open(f"{save_prefix}_diff.txt", "w", encoding="utf-8") as f:
        for item in diff_list:
            f.write(f"{item}\n")
    
    return diff_list

def total_text(text):
    """
    计算文本总长度，去掉换行符和中英文标点。
    text 可以是字符串或列表（每行一条字幕）
    """
    # 如果是列表，先合并成字符串
    if isinstance(text, list):
        text = "".join(text)

    # 去掉中英文标点和换行
    clean_text = re.sub(r'[。！？；\n.!?;，,]', '', text)
    return clean_text

def build_prompt(srt_chunk, word_chunk):
    return f"""
你是一个字幕校对助手。  
输入一（字幕文本）：{srt_chunk}  
输入二（Word 文档参考内容）：{word_chunk}  

任务要求：  
1. 根据 Word 文档内容，修正字幕文本中的错别字、同音字或专有名词。若修正基于 Word 文档，请在修改报告中标注“参考 Word 修正”。  
2. 如果字幕文本存在与语义不符的错误，请修正，并在修改报告中标注“gpt语义修正”。  
3. 保持口语特征和语气词，避免大段删减，仅做必要修正。  

输出：  
A. 完整优化后的字幕文本（仅对应输入一）  
B. 修改报告（表格形式，包含：行号 | 原文 | 修改后 | 修改来源 | 修改原因）  
"""

def clean_gpt_subtitle_text(text):
    """
    清理 GPT 输出中的说明文字，只保留字幕内容
    """
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = line.strip()
        # 忽略空行和说明性行
        if not line:
            continue
        if line.startswith("A.") or line.startswith("完整优化") or line.startswith("B.") or line.startswith("修改报告"):
            continue
        cleaned.append(line)
    return cleaned

def process_in_chunks(srt_text, word_text, client):
    """
    分块处理字幕文本与 Word 文本，调用 GPT 优化字幕
    返回：
        all_text: list，清理后的字幕行
        all_reports: list，只有有修改的报告条目
    """
    srt_chunks, word_chunks = align_chunks(srt_text, word_text)
    all_text, all_reports = [], []

    for i, (srt_chunk, word_chunk) in enumerate(zip(srt_chunks, word_chunks)):
        prompt = build_prompt(srt_chunk, word_chunk)

        response = client.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        output = response.choices[0].message.content

        if "修改报告" in output:
            text_part, report_part = output.split("修改报告", 1)
            # 清理字幕文本
            cleaned_text = clean_gpt_subtitle_text(text_part)
            all_text.extend(cleaned_text)

            # 处理报告，只在有实际改动时才添加
            report_content = report_part.strip()
            if report_content and len(report_content) > 5 and not report_content.lower().startswith("无修改"):
                all_reports.append("修改报告" + report_content)
        else:
            # 没有修改报告，直接处理字幕文本
            cleaned_text = clean_gpt_subtitle_text(output)
            all_text.extend(cleaned_text)

    return all_text, all_reports
