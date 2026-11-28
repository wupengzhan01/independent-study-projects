"""Recursive folder scan and skip-existing outputs."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

import os

import re


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global whisper
    import whisper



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



def transcribe_mp3(mp3_path: str):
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
            sentences = split_sentences(text)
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



def batch_transcribe(root_folder: str):
    """递归扫描文件夹，处理所有 mp3"""
    for dirpath, _, filenames in os.walk(root_folder):
        for file in filenames:
            if file.lower().endswith(".mp3"):
                mp3_path = os.path.join(dirpath, file)
                base, ext = os.path.splitext(mp3_path)
                srt_path = base + "_sentence.srt"
                
                # 如果对应的 _sentence.srt 已存在，则跳过
                if os.path.exists(srt_path):
                    print(f"⚠️ 已存在 {srt_path}，跳过 {mp3_path}")
                    continue
                transcribe_mp3(mp3_path)

def historical_entry():
    """Run the old workflow only after explicit opt-in and input/dependency setup."""
    global model, root_dir
    _prepare_historical_dependencies()
    # 加载模型（可以换成 small / medium / large）
    model = whisper.load_model("medium")

    root_dir = r"录音"
    batch_transcribe(root_dir)

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
