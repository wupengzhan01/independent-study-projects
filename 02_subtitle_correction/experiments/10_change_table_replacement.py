"""Parse term replacements and apply them in Python."""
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



def split_text_with_numbers(text):
    # 匹配数字（包含小数点和千分位逗号，中英文都支持）
    num_pattern = r'\d+(?:[.,，．]\d+)*'
    numbers = []

    # 用 re.sub 回调替换成占位符，防止冲突
    def repl(m):
        idx = len(numbers)
        numbers.append(m.group())
        return f"__NUM{idx}__"

    new_text = re.sub(num_pattern, repl, text)

    # 按中英文标点切分（排除 . 和 ，在数字里的情况）
    parts = re.split(r'([。！？；；,.!?;，])', new_text)

    # 合并标点并还原数字
    sentences = []
    for i in range(0, len(parts), 2):
        seg = parts[i].strip()
        punct = parts[i+1] if i+1 < len(parts) else ""
        if seg:
            # 还原占位符
            for idx, num in enumerate(numbers):
                seg = seg.replace(f"__NUM{idx}__", num)
            sentences.append(seg + punct)

    return sentences


def extract_text_and_numbers(text):
    """提取文本和数字列表"""
    numbers = re.findall(r'\d{1,3}(?:[,，]\d{3})*|\d+', text)
    text_only = re.sub(r'\d{1,3}(?:[,，]\d{3})*|\d+', '', text)
    return text_only.strip(), numbers


def parse_change_report_to_list(report_text):
    """
    解析 GPT 的修改报告表格，返回 list of dict
    每条 dict 包含 'orig' 和 'new'
    """
    changes = []
    # 匹配 | 序号 | 原文 | 修正后 | ... |
    pattern = r'\|\s*\d+\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|'
    matches = re.findall(pattern, report_text)
    for orig, new in matches:
        changes.append({"orig": orig, "new": new})
    return changes



def apply_changes_to_srt(srt_segments, changes_list):
    """
    根据 changes_list 修改 srt_segments 的 text。
    srt_segments: [{'index':..., 'start':..., 'end':..., 'text':...}, ...]
    changes_list: [{'orig':..., 'new':...}, ...]
    """
    for seg in srt_segments:
        orig_text = seg['text']
        new_text = orig_text
        for change in changes_list:
            if change['orig'] in new_text:
                new_text = new_text.replace(change['orig'], change['new'])
        # 如果有修改，打印变化
        if new_text != orig_text:
            print(f"原文: {orig_text}\n修改后: {new_text}\n---")
            seg['text'] = new_text
    return srt_segments

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
