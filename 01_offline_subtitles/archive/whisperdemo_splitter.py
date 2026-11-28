"""Earlier punctuation-only baseline from whisperdemo.py."""
import re

def split_sentences(text):
    """
    按中英文标点断句，包括：
    中文：。！？；，
    英文：.!?;,
    """
    sentences = re.split(r'([。！？；，.!?;,])', text)
    result = []
    temp = ""
    for s in sentences:
        if s.strip() == "":
            continue
        temp += s
        if s in "。！？；，.!?;,":
            result.append(temp)
            temp = ""
    if temp:
        result.append(temp)
    return result

def format_time(seconds: float) -> str:
    """秒数转成 SRT 时间格式"""
    ms = int((seconds - int(seconds)) * 1000)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
