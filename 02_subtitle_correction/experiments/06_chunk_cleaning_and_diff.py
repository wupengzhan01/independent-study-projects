"""Clean chunk output and compare reconstructed text."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

## 有问题的话执行
# pip install --upgrade python-docx openai-whisper openai
import os

import re

import difflib


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global OpenAI, docx, httpx
    import docx  

    from openai import OpenAI

    import httpx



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
            model="gpt-4o-mini",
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

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
