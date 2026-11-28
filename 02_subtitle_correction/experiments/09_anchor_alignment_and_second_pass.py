"""Anchor-based matching and a separate rewrite pass."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

## 有问题的话执行
# pip install --upgrade python-docx openai-whisper openai
import os

import json

import re

import difflib


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global OpenAI, docx, httpx, requests
    import docx  

    import requests

    import httpx

    # 任务要求：
    # 1. 专有名词严格匹配Word文档
    # 2. 修正错别字和语义错误  
    # 3. 保持原口语风格

    from openai import OpenAI

def align_subtitles(srt_segments, optimized_subtitles, window=6, show_changes=True):
    """
    用优化后的字幕替换原始srt_segments中的text
    - 依据text的开头和结尾去匹配optimized_subtitles中的句子
    - 匹配成功则替换，否则保持不变
    - 如果 show_changes=True，会在屏幕打印修改报告
    """
    new_segments = []
    changes = []

    for seg in srt_segments:
        orig_text = seg["text"]
        replaced_text = orig_text  # 默认不变

        if not orig_text.strip():
            new_segments.append(seg)
            continue

        # 取前后若干字符作为匹配窗口
        start_key = orig_text[:window]
        end_key = orig_text[-window:]

        # 在优化后的字幕里找候选
        for opt in optimized_subtitles:
            if opt.startswith(start_key) and opt.endswith(end_key):
                replaced_text = opt
                break

        # 如果有变化，记录下来
        if replaced_text != orig_text:
            changes.append({
                "index": seg["index"],
                "original": orig_text,
                "updated": replaced_text
            })

        # 更新segment
        new_segments.append({
            "index": seg["index"],
            "start": seg["start"],
            "end": seg["end"],
            "text": replaced_text
        })

    # 屏幕输出变化报告
    if show_changes and changes:
        print("\n=== 修改报告 ===")
        for c in changes:
            print(f"行 {c['index']} | 原文: {c['original']} | 修改后: {c['updated']}")

    return new_segments, changes



def UpdateSTR(srt_text, word_text, api_key):
    """
    简化的字幕校对函数（不使用工具调用）
    """
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    prompt = f"""
你是一名专业字幕校对员，负责严格依据优化文本对原始字幕进行精准修正。

# 输入
- 输入一（原始字幕文件）：{srt_text}
- 输入二（优化后的纯文本内容）：{word_text}


# 核心任务
你的任务是根据“输入二（优化后的纯文本内容）”来修订“输入一（原始字幕文件）”中的**文本部分**。

# 绝对规则
1.  **严禁修改时间戳**：必须保留原始SRT文件中的所有时间码（如 `00:00:01,500 --> 00:00:04,000`）、序号、空行等所有格式和结构。任何对时间戳或格式的修改都是不可接受的。
2.  **仅修改文本内容**：你的修改范围仅限于字幕块内的文字部分（即时间戳后面的那行或两行文字）。
3.  基于优化后的纯文本内容对原始字幕文件进行修订，尽量保证每个文字部分变化不大（除非是数字部分）

输出：  
A. 完整优化后的字幕文本  
B. 修改报告
"""
    
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=8000
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"API调用错误: {e}")
        return None

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
