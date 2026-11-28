"""Reference paragraph matching and punctuation transfer."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

import os

import re

import difflib


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global Document, whisper
    import whisper

    from docx import Document

# 全局 current_idx
def best_match_idx(text, nlp_texts, threshold=0.6):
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
        pure_text = re.sub(r'[。！？；，.!?;,]', '', text)
        pure_cand = re.sub(r'[。！？；，.!?;,]', '', cand_text)

        # 包含判定
        if pure_text in pure_cand or pure_cand in pure_text:
            ratio = 1.0
        else:
            ratio = difflib.SequenceMatcher(None, pure_text, pure_cand).ratio()
        scores.append((i, ratio))

    best_idx, best_score = max(scores, key=lambda x: x[1])
    if best_score >= threshold:
        return best_idx
    return None

def split_sentences_by_template(text, nlp_texts):
    """
    使用 nlp_texts[current_idx]["text"] 的标点对 text 分句，并更新全局 current_idx。
    """
    global current_idx

    # 找最匹配的 idx
    best_idx = best_match_idx(text, nlp_texts)
    if best_idx is None:
        # 未匹配到，返回原句
        return [text.strip()]

    # 匹配成功，更新全局 current_idx
    current_idx = best_idx
    template_text = nlp_texts[current_idx]["text"]

    # 提取模板中的标点
    puncts = re.findall(r"[。！？；，.!?;,]", template_text)
    if not puncts:
        return [text.strip()]

    # 按模板标点分句
    result = []
    temp = ""
    idx_text = 0
    idx_template = 0
    while idx_text < len(text) and idx_template < len(template_text):
        temp += text[idx_text]
        if template_text[idx_template] in puncts:
            result.append(temp.strip())
            temp = ""
        idx_text += 1
        idx_template += 1
    if temp:
        result.append(temp.strip())

    return result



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


def getnlptext(word_file):
    """
    从 Word 文档中解析对话内容，仅保留 Speaker A / Speaker B 开头的段落。
    跳过标题或无角色开头的段落。
    
    返回:
        list: [{"speaker": "Speaker A", "text": ...}, {"speaker": "Speaker B", "text": ...}]
    """
    if not word_file:
        raise ValueError("word_file 不能为空")

    nlp_texts = []
    doc = Document(word_file)

    # 只认 Speaker A / Speaker B 两个角色，中英文冒号都支持
    pattern = re.compile(r"^(Speaker A|Speaker B)[：:](.*)$")

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        match = pattern.match(text)
        if match:
            speaker, content = match.groups()
            nlp_texts.append({
                "speaker": speaker.strip(),
                "text": content.strip()
            })
        # 否则自动跳过（标题、旁白等）
    
    return nlp_texts


def format_time(seconds: float) -> str:
    """秒数转成 SRT 时间格式"""
    ms = int((seconds - int(seconds)) * 1000)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"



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
                docx_files = [f for f in filenames if f.lower().endswith(".docx")]
                if docx_files:
                    print(f"在 {dirpath} 下找到 DOCX 文件: {docx_files}")
                    # 这里可以记录
                    for docx in docx_files:
                        docx_path = os.path.join(dirpath, docx)

                nlp_texts=getnlptext(docx_path)
                transcribe_mp3(mp3_path,nlp_texts)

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
