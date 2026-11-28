"""Pair subtitle chunks with a larger reference excerpt."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

## 有问题的话执行
# pip install --upgrade python-docx openai-whisper openai
import os

import re


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global OpenAI, docx, httpx
    import docx  

    from openai import OpenAI

    import httpx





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
    word_sentences = split_by_punctuation(word_text, max_chars=1500)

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



def process_in_chunks(srt_text, word_text, client):
    srt_chunks, word_chunks = align_chunks(srt_text, word_text)

    all_text, all_reports = [], []

    for i, (srt_chunk, word_chunk) in enumerate(zip(srt_chunks, word_chunks)):
        prompt = build_prompt(srt_chunk, word_chunk)

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        output = response.choices[0].message.content

        if "修改报告" in output:
            text_part, report_part = output.split("修改报告", 1)
            all_text.append(text_part.strip())
            all_reports.append("修改报告" + report_part.strip())
        else:
            all_text.append(output.strip())

    return "\n".join(all_text), "\n".join(all_reports)

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
