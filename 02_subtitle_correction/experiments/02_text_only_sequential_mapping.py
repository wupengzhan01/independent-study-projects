"""Rewrite text separately and map lines back to cues."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher



def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global OpenAI, docx
    import docx  

    ## 有问题的话执行
    # pip install --upgrade python-docx openai-whisper openai

    from openai import OpenAI


# === 读取 Word 文档作为参考 ===
def read_word(path):
    doc = docx.Document(path)
    text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    return text


# === 读取 SRT 文件为列表，每个元素包含 index, start, end, text ===
def read_srt(path):
    segments = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().isdigit():
            idx = int(lines[i].strip())
            time_line = lines[i+1].strip()
            start, end = time_line.split(" --> ")
            text_lines = []
            j = i + 2
            while j < len(lines) and lines[j].strip() != "":
                text_lines.append(lines[j].strip())
                j += 1
            text = "".join(text_lines)
            segments.append({"index": idx, "start": start, "end": end, "text": text})
            i = j
        else:
            i += 1
    return segments


# === 写 SRT 文件 ===
def write_srt(path, segments):
    with open(path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(f"{seg['index']}\n")
            f.write(f"{seg['start']} --> {seg['end']}\n")
            f.write(f"{seg['text']}\n\n")


# === 写优化报告 ===
def write_report(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def historical_entry():
    """Run the old workflow only after explicit opt-in and input/dependency setup."""
    global _, base, client, ext, new_line, optimized_lines, optimized_srt_file, optimized_text, output, prompt, report, report_file, response, seg, srt_file, srt_segments, srt_text_for_gpt, text, word_file, word_text
    _prepare_historical_dependencies()
    client = OpenAI(api_key=os.environ.get("LLM_API_KEY", ""))


    # === 路径设置 ===
    srt_file = 'input/input.srt'

    word_file = 'input/reference.docx'


    # === 自动生成优化文件名 ===
    base, ext = os.path.splitext(srt_file)

    optimized_srt_file = f"{base}_优化{ext}"

    report_file = f"{base}_优化报告.txt"


    # === 读取内容 ===
    srt_segments = read_srt(srt_file)

    word_text = read_word(word_file)


    # === 构造 GPT prompt ===
    # 将 SRT 的编号和文本分开，只传文本给 GPT，保留时间戳不变
    srt_text_for_gpt = "\n".join(f"{seg['index']}: {seg['text']}" for seg in srt_segments)


    prompt = f"""
    你是一个字幕校对助手。

    我会给你两个输入：
    1. 一个 SRT 字幕文件的文本内容（每行格式：编号: 文本，时间戳已单独提供，不需要修改）
    2. 一个 Word 文档的参考内容

    任务：
    - 保持 SRT 文件的编号和时间戳不变
    - 校正 SRT 文件里的错别字（如果根据 SRT 自身内容修正，请标注为“自检纠正”）
    - 根据 Word 文档的内容，修正同音字或专有名词，使其与 Word 文档保持一致（请标注为“参考 Word 修正”）
    - 输出两个部分：
      A. 完整优化后的 SRT 文件（只修改文本内容，时间戳不变）
      B. 修改报告，格式如下：
           原文 / 修改后 / 修改来源 / 修改原因

    参考文档：
    {word_text}

    字幕文本：
    {srt_text_for_gpt}
    """


    # === 调用 GPT ===
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )


    output = response.choices[0].message.content


    # === 拆分 GPT 输出（用 "修改报告" 分隔） ===
    if "修改报告" in output:
        optimized_text, report = output.split("修改报告", 1)
        optimized_text = optimized_text.strip()
        report = "修改报告" + report.strip()
    else:
        optimized_text = output.strip()
        report = "⚠️ GPT 没有单独输出修改报告，请检查 Prompt。"


    # === 将优化文本合并回 SRT 时间戳 ===
    optimized_lines = optimized_text.splitlines()

    for seg, new_line in zip(srt_segments, optimized_lines):
        # 去掉编号部分（如 "1: 文本"）
        if ":" in new_line:
            _, text = new_line.split(":", 1)
            seg['text'] = text.strip()
        else:
            seg['text'] = new_line.strip()


    # === 保存结果 ===
    write_srt(optimized_srt_file, srt_segments)

    write_report(report_file, report)


    print(f"优化后的字幕已保存：{optimized_srt_file}")

    print(f"优化报告已保存：{report_file}")

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
