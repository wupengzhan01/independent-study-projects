"""Revise interval-boundary selection."""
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
    if not result:
        result = [pure_text_clean.strip()]
    return result

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
