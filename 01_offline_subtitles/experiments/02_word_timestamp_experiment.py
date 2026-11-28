"""Word timestamps and punctuation splitting."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher


# 转录并生成字幕
# result = model.transcribe(r"sample_audio\sample_audio.mp3", language="zh")







# with open("sample_audio\sample_audio.txt", "w", encoding="utf-8") as f:
#     f.write(result["text"])
# # 导出为 SRT 格式
# with open("sample_audio\sample_audio.srt", "w", encoding="utf-8") as f:
#     for i, segment in enumerate(result["segments"], start=1):
#         # whisper 会提供每段的开始和结束时间
#         start = segment["start"]
#         end = segment["end"]
#         text = segment["text"].strip()

#         # 格式化时间 (hh:mm:ss,ms)
#         def format_time(seconds):
#             ms = int((seconds - int(seconds)) * 1000)
#             h = int(seconds // 3600)
#             m = int((seconds % 3600) // 60)
#             s = int(seconds % 60)
#             return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

#         f.write(f"{i}\n{format_time(start)} --> {format_time(end)}\n{text}\n\n")





## new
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
    # 正则匹配标点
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

def historical_entry():
    """Run the old workflow only after explicit opt-in and input/dependency setup."""
    global char_count, f, h, idx, m, model, ms, result, s, segment, sent, sent_end, sent_len, sent_start, sentences, text, word_idx, word_info, words
    _prepare_historical_dependencies()
    # 加载模型
    model = whisper.load_model("medium")


    # 2. Whisper 转录
    result = model.transcribe('input/audio.mp3',
                              language="zh",
                              word_timestamps=True)


    # 3. 按句子生成精确时间 SRT
    with open('input/input.srt', "w", encoding="utf-8") as f:
        idx = 1
        for segment in result["segments"]:
            words = segment["words"]  # 每个词包含 start, end, word
            text = segment["text"].strip()

            # 按中文句子切分
            sentences = split_sentences(text)
            word_idx = 0  # 词索引
            for sent in sentences:
                sent_start = None
                sent_end = None
                sent_len = len(sent)
                char_count = 0
                # 遍历词，将句子对应的词找出起止时间
                while word_idx < len(words) and char_count < sent_len:
                    word_info = words[word_idx]
                    if sent_start is None:
                        sent_start = word_info["start"]
                    sent_end = word_info["end"]
                    char_count += len(word_info["word"])
                    word_idx += 1

                # 格式化时间函数
                def format_time(seconds):
                    ms = int((seconds - int(seconds)) * 1000)
                    h = int(seconds // 3600)
                    m = int((seconds % 3600) // 60)
                    s = int(seconds % 60)
                    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

                f.write(f"{idx}\n{format_time(sent_start)} --> {format_time(sent_end)}\n{sent}\n\n")
                idx += 1

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
