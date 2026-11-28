"""Initial DOCX dialogue intake."""
import json
import os
import subprocess
import sys
import time


def Document(path):
    """Load the Word reader for DOCX input."""
    from docx import Document as read_document
    return read_document(path)


def _prepare_historical_dependencies():
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")


def _load_dialogue_json():
    """Read the dialogue records from PODCAST_DIALOGUE_JSON."""
    from pathlib import Path
    path = os.environ.get("PODCAST_DIALOGUE_JSON")
    if not path:
        raise ValueError("Set PODCAST_DIALOGUE_JSON to your own dialogue records.")
    return json.loads(Path(path).read_text(encoding="utf-8"))

def historical_entry():
    _prepare_historical_dependencies()
    # Word 文件路径
    word_file = os.environ.get("PODCAST_REFERENCE_DOCX", "input/reference.docx")

    # 角色映射
    speaker_map = json.loads(os.environ.get("PODCAST_SPEAKER_MAP_JSON", "{}"))

    # 创建空列表存储结果
    nlp_texts = []

    # 读取 Word 文档
    doc = Document(word_file)

    # 假设每段文本格式为：角色：内容
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        # 解析格式 "Speaker A：文本内容"
        if "：" in text:
            speaker_name, content = text.split("：", 1)
            # 根据 speaker_map 反查 key
            for key, name in speaker_map.items():
                if name == speaker_name:
                    nlp_texts.append({"speaker": key, "text": content})
                    break

    # 输出结果
    for item in nlp_texts:
        print(item)
    return nlp_texts

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
