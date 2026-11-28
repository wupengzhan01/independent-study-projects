"""Map reference punctuation to normalized end indices."""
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
# PUNCTS = "。！？；，.!?;,"
PUNCTS = "。！？；，.!?;,——–"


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
def split_text_end_indices_pure(template_text: str):
    """
    按标点分句（保留数字内部的 , 和 .），
    返回每个片段在纯文本（去标点、空格后的文本）中的结束索引。
    """
    # 保护数字内部的 , 和 .
    text_protected = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', template_text)

    end_indices = []
    start = 0
    pure_len = 0  # 累积纯文本长度

    for i, ch in enumerate(text_protected):
        if ch in PUNCTS:
            if i > start:
                seg = text_protected[start:i]
                # 去掉标点和空格
                seg_clean = re.sub(rf"[{PUNCTS}\s]", "", seg).replace("<NUMSEP>", ".")
                if seg_clean:
                    pure_len += len(seg_clean)
                    end_indices.append(pure_len)
            start = i + 1
    # 添加最后一段
    if start < len(text_protected):
        seg = text_protected[start:]
        seg_clean = re.sub(rf"[{PUNCTS}\s]", "", seg).replace("<NUMSEP>", ".")
        if seg_clean:
            pure_len += len(seg_clean)
            end_indices.append(pure_len)

    return end_indices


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

    

def split_text_by_match_using_end_indices(pure_text_clean, end_indices, start_idx, match_len):
    result = []
    current_pos = 0
    end_match = start_idx + match_len

    for seg_end in end_indices:
        seg_start = seg_end - (seg_end - current_pos)  # 可简化为 current_pos
        if seg_end <= start_idx:
            current_pos = seg_end
            continue
        elif seg_start >= end_match:
            break
        else:
            overlap_start = max(seg_start, start_idx)
            overlap_end = min(seg_end, end_match)
            part_len = overlap_end - overlap_start
            part = pure_text_clean[current_pos: current_pos + part_len]
            if part.strip():
                result.append(part.strip())
            current_pos += part_len

    if current_pos < match_len:
        result.append(pure_text_clean[current_pos:match_len].strip())

    return result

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
    # segments = re.split(rf"[{PUNCTS}]", template_text)
    # segments = [seg.strip() for seg in segments if seg.strip()]
    segments=split_text_preserve_numbers(template_text)
    end_indices = split_text_end_indices_pure(template_text)
    match_ok,indx0,seglen=match_text_with_template(pure_text,pure_template)
    if match_ok:
        matched_text = pure_template[indx0: indx0 + seglen]
    result=split_text_by_match_using_end_indices(pure_text, end_indices, indx0, seglen)


    return [r for r in result if r]

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
