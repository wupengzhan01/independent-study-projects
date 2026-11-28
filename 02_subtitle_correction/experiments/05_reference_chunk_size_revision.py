"""Revise the reference excerpt allocation."""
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

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
