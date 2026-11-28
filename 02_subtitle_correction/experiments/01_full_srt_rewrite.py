"""Full SRT and reference in one prompt."""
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


# === 读取 SRT 文件 ===
def read_srt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# === 写 SRT 文件 ===
def write_srt(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# === 写优化报告 ===
def write_report(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def historical_entry():
    """Run the old workflow only after explicit opt-in and input/dependency setup."""
    global client, optimized_srt, optimized_srt_file, output, prompt, report, report_file, response, srt_file, srt_text, word_file, word_text
    _prepare_historical_dependencies()
    client = OpenAI(api_key=os.environ.get("LLM_API_KEY", ""))


    # === 路径设置 ===
    srt_file = 'input/input.srt'

    word_file = 'input/reference.docx'

    optimized_srt_file = 'input/input.srt'

    report_file = 'input/reference.txt'


    # === 读取内容 ===
    srt_text = read_srt(srt_file)

    word_text = read_word(word_file)


    # === 构造 GPT prompt ===
    prompt = f"""
    你是一个字幕校对助手。  
    我会给你两个输入：
    1. 一个 SRT 字幕文件（包含时间戳和文本）  
    2. 一个 Word 文档的参考内容  

    任务：
    - 保持 SRT 文件的编号和时间戳不变  
    - 校正 SRT 文件里的错别字  
    - 根据 Word 文档的内容，修正字幕中的同音字或专有名词，使其与 Word 文档保持一致  
    - 输出两个部分：
      A. 完整的优化后的 SRT 文件  
      B. 一个修改报告（只列出有修改的地方，格式：行号 / 原文 / 修改后 / 修改原因）  

    参考文档：
    {word_text}

    字幕内容：
    {srt_text}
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
        optimized_srt, report = output.split("修改报告", 1)
        optimized_srt = optimized_srt.strip()
        report = "修改报告" + report.strip()
    else:
        optimized_srt = output.strip()
        report = "⚠️ GPT 没有单独输出修改报告，请检查 Prompt。"


    # === 保存结果 ===
    write_srt(optimized_srt_file, optimized_srt)

    write_report(report_file, report)


    print(f"优化后的字幕已保存：{optimized_srt_file}")

    print(f"优化报告已保存：{report_file}")

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
