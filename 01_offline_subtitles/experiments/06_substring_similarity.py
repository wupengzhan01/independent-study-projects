"""Contained text versus fuzzy-match candidates."""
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



def is_contained_or_similar(pure_text, pure_cand, threshold=0.5):
    """
    判断 pure_text 是否“包含”在 pure_cand 中（允许错字），
    或者相似度超过阈值。
    """
    # 计算最长匹配块比例
    sm = SequenceMatcher(None, pure_text, pure_cand)
    match_ratio = sm.find_longest_match(0, len(pure_text), 0, len(pure_cand)).size / len(pure_text)

    # match_ratio 高于阈值，认为包含
    if match_ratio >= threshold:
        return True
    return False

def best_match_idx(text, nlp_texts, threshold=0.5):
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

        if is_contained_or_similar(pure_text, pure_cand, threshold=threshold):
            ratio = 1.0
        else:
            # 如果不“部分包含”，再计算整体相似度
            ratio = SequenceMatcher(None, pure_text, pure_cand).ratio()

        scores.append((i, ratio))

    best_idx, best_score = max(scores, key=lambda x: x[1])
    if best_score >= threshold:
        return best_idx
    return None

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
