"""Sliding-window matching within a longer template."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

import os

import re

import difflib

from difflib import SequenceMatcher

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



# def is_contained_or_similar(pure_text, pure_cand, threshold=0.5):
#     """
#     判断 pure_text 是否“包含”在 pure_cand 中（允许错字），
#     或者相似度超过阈值。
#     """
#     # 计算最长匹配块比例
#     sm = SequenceMatcher(None, pure_text, pure_cand)
#     match_ratio = sm.find_longest_match(0, len(pure_text), 0, len(pure_cand)).size / len(pure_text)

#     # match_ratio 高于阈值，认为包含
#     if match_ratio >= threshold:
#         return True
#     return False
def is_contained_or_similar(pure_text, pure_cand, threshold=0.5):
    """
    判断 pure_text 是否“包含”在 pure_cand 中（允许错字），或者相似度超过阈值。
    
    返回：
        bool: 是否匹配成功
    """
    len_text = len(pure_text)
    best_ratio = 0
    
    # 滑动窗口遍历 pure_cand
    for i in range(len(pure_cand) - len_text + 1):
        window = pure_cand[i:i+len_text]
        ratio = SequenceMatcher(None, pure_text, window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
        if best_ratio >= 0.95:  # 足够高直接返回 True
            return True
    
    # 最终根据 threshold 判断
    return best_ratio >= threshold


def match_text_with_template(pure_text, pure_template, threshold=0.5):
    best_ratio = 0
    best_index = 0
    len_text = len(pure_text)
    
    # 滑动窗口
    for i in range(len(pure_template) - len_text + 1):
        window = pure_template[i:i+len_text]
        ratio = SequenceMatcher(None, pure_text, window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_index = i
        if best_ratio >= 0.95:  # 足够高就提前返回
            break
    
    if best_ratio >= threshold:
        return True, best_index, len_text
    else:
        return False, None, 0

    
def split_sentences_by_template(text, template_text, threshold=0.7):
    """按模板标点对 text 进行切分"""
    pure_text = clean_text(text)
    pure_template = clean_text(template_text)

    # ✅ 优先判断包含情况
    # if pure_text in pure_template :
    if is_contained_or_similar(pure_text, pure_template, threshold=0.5):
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

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
