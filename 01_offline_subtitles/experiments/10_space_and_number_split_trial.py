"""Compare punctuation, spaces and reference-guided alternatives."""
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


def split_text_preserve_numbers(text: str):
    """
    按标点分句（不保留标点），同时保留数字内部的逗号和小数点不切分。
    
    返回：list，每个元素为一段文本
    """
    # 用占位符保护数字内部的 , 和 .
    text_protected = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', text)

    # 按标点切分（不保留标点）
    segments = re.split(rf'[{PUNCTS}]', text_protected)

    # 去空和还原数字占位符
    result = [seg.replace("<NUMSEP>", ".").strip() for seg in segments if seg.strip()]

    return result


def split_text_preserve_numbersv2(text: str):
    """
    按标点和空格分句（不保留分隔符），
    同时保留数字内部的逗号和小数点不切分。
    
    返回：list，每个元素为一段文本
    """
    # 用占位符保护数字内部的 , 和 .
    text_protected = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', text)

    # 按标点或空格切分（不保留分隔符）
    segments = re.split(rf'[{PUNCTS}\s]+', text_protected)

    # 去空和还原数字占位符
    result = [seg.replace("<NUMSEP>", ".").strip() for seg in segments if seg.strip()]

    return result



def transcribe_mp3(mp3_path: str,intext):
    """对单个 mp3 转录并生成对应 srt"""
    print(f"正在处理: {mp3_path}")

    # result = model.transcribe(mp3_path, language="zh", word_timestamps=True)
    result = model.transcribe(mp3_path, language="Chinese", initial_prompt="以下是普通话句子", word_timestamps=True)
     

    # srt 文件路径
    base, ext = os.path.splitext(mp3_path)
    srt_path = base + "_sentence.srt"

    with open(srt_path, "w", encoding="utf-8") as f:
        idx = 1
        for segment in result["segments"]:
            words = segment["words"]  # 每个词包含 start, end, word
            text = segment["text"].strip()

            # 按句子切分
            # sentences = split_sentences(text)
            # sentences=split_text_preserve_numbers(text) ## or
            sentences=split_text_preserve_numbersv2(text)  ## v1
            # sentences = process_text(text, intext)  v0
            word_idx = 0
            for sent in sentences:
                sent_start, sent_end = None, None
                sent_len = len(sent)
                char_count = 0
                while word_idx < len(words) and char_count < sent_len:
                    word_info = words[word_idx]
                    if sent_start is None:
                        sent_start = word_info["start"]
                    sent_end = word_info["end"]
                    char_count += len(word_info["word"])
                    word_idx += 1

                if sent_start is not None and sent_end is not None:
                    f.write(
                        f"{idx}\n{format_time(sent_start)} --> {format_time(sent_end)}\n{sent}\n\n"
                    )
                    idx += 1

    print(f"已生成: {srt_path}")

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
