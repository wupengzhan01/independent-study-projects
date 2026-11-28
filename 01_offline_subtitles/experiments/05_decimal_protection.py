"""Protect separators inside numbers before matching."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

import os

import re

import difflib

# 全局 current_idx
current_idx =0

# 全局标点符号（中英文常见断句符号）
PUNCTS = "。！？；，.!?;,"


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global Document, whisper
    import whisper

    from docx import Document

def clean_text(text: str) -> str:
    """
    去除文本中的标点符号和空格（含中英文空格），
    保留数字内部的逗号和小数点。
    """
    # 用占位符保护数字内部的 , 和 .
    text = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', text)

    # 去除其他标点
    text = re.sub(rf"[{PUNCTS}]", "", text)

    # 去空格（中英文空格）
    text = re.sub(r"[\s\u3000]", "", text)

    # 还原数字内部的 , 和 .
    text = text.replace("<NUMSEP>", ".")

    return text

def best_match_idx(text, nlp_texts, threshold=0.6):
    """
    在 nlp_texts[current_idx] 和 nlp_texts[current_idx+1] 中寻找与 text 最匹配的句子。
    支持纯文字包含判定，匹配成功返回 idx，否则 None
    """
    global current_idx
    candidates = []
    for i in [current_idx, current_idx + 1]:
        if i < len(nlp_texts):
            candidates.append((i, nlp_texts[i]["text"]))

    scores = []
    for i, cand_text in candidates:
        # 去掉标点，只匹配纯文字部分
        pure_text =clean_text(text)      #re.sub(r'[。！？；，.!?;,]', '', text)
        pure_cand =clean_text(cand_text) #re.sub(r'[。！？；，.!?;,]', '', cand_text)

        # 包含判定
        if pure_text in pure_cand or pure_cand in pure_text:
            ratio = 1.0
        else:
            ratio = difflib.SequenceMatcher(None, pure_text, pure_cand).ratio()
        scores.append((i, ratio))

    best_idx, best_score = max(scores, key=lambda x: x[1])
    if best_score >= threshold:
        return best_idx
    return None

def split_sentences_by_template(text, template_text, threshold=0.7):
    """按模板标点对 text 进行切分"""
    pure_text = clean_text(text)
    pure_template = clean_text(template_text)

    # ✅ 优先判断包含情况
    if pure_text in pure_template :
        match_ok = True
    else:
        # 再判断相似度
        ratio = difflib.SequenceMatcher(None, pure_text, pure_template).ratio()
        match_ok = ratio >= threshold

    if not match_ok:
        return [text.strip()]

    # 提取模板分块（按标点）
    segments = re.split(rf"[{PUNCTS}]", template_text)
    segments = [seg.strip() for seg in segments if seg.strip()]

    result = []
    current_pos = 0
    pure_text = clean_text(text)

    for seg in segments:
        seg_clean = clean_text(seg)
        if not seg_clean:
            continue

        # 在 pure_text 中查找 seg_clean 的位置
        start = pure_text.find(seg_clean, current_pos)
        if start == -1:
            continue

        end = start + len(seg_clean)
        # 将原 text 对应片段截取出来（保留空格/符号）
        original_part = text[start:end]
        result.append(original_part.strip())

        current_pos = end

    if current_pos < len(text):
        remaining = text[current_pos:].strip()
        if remaining:
            result.append(remaining)

    return [r for r in result if r]


def process_text(text, nlp_texts):
    """主流程：匹配 + 切分"""
    global current_idx
    best_idx = best_match_idx(text, nlp_texts)
    if best_idx is None:
        return [text.strip()]  # 未匹配
    current_idx = best_idx
    template_text = nlp_texts[current_idx]["text"]
    return split_sentences_by_template(text, template_text)

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
