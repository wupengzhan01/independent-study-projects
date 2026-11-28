"""Return to full context with stricter term and semantic rules."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

## 有问题的话执行
# pip install --upgrade python-docx openai-whisper openai
import os

import re

import difflib


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global OpenAI, docx, httpx
    import docx  

    from openai import OpenAI

    import httpx


# === 读取 Word 文档 ===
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



def total_text(text):
    """
    计算文本总长度，去掉换行符和中英文标点。
    text 可以是字符串或列表（每行一条字幕）
    """
    # 如果是列表，先合并成字符串
    if isinstance(text, list):
        text = "".join(text)

    # 去掉中英文标点和换行
    clean_text = re.sub(r'\n', '', text)
    return clean_text


def clean_gpt_subtitle_text(text):
    """
    清理 GPT 输出中的说明文字，只保留字幕内容
    """
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = line.strip()
        # 忽略空行和说明性行
        if not line:
            continue
        if line.startswith("A.") or line.startswith("完整优化") or line.startswith("B.") or line.startswith("修改报告"):
            continue
        cleaned.append(line)
    return cleaned

def historical_entry():
    """Run the old workflow only after explicit opt-in and input/dependency setup."""
    global a, all_reports, all_text, base, cleaned_text, client, ext, gpttext, http_client, myopenaikey, optimized_srt_file, output, prompt, proxy, report_content, report_file, report_part, response, seg, srt_file, srt_segments, srt_text_for_gpt, srt_text_for_gpt1, text_part, word_file, word_text
    _prepare_historical_dependencies()
    proxy = os.environ.get("HTTPS_PROXY")


    http_client = httpx.Client(
        proxies={
            "http://": proxy,
            "https://": proxy,
        },
        timeout=300
    )



    myopenaikey=os.environ.get("LLM_API_KEY", "")

    client = OpenAI(http_client=http_client, api_key=myopenaikey)



    # === 路径设置 ===
    srt_file = 'input/input.srt'

    word_file = 'input/reference.docx'


    # === 自动生成输出文件名 ===
    base, ext = os.path.splitext(srt_file)

    optimized_srt_file = f"{base}_优化{ext}"

    report_file = f"{base}_优化报告.txt"


    # === 读取内容 ===
    srt_segments = read_srt(srt_file)

    word_text = read_word(word_file)


    # === 构造 GPT prompt ===
    # 只传文字内容给 GPT，不传时间戳
    srt_text_for_gpt = "\n".join(seg['text'] for seg in srt_segments)

    srt_text_for_gpt1=total_text(srt_text_for_gpt)



    # 5. 基于上面优化的结果，最后对字幕文本进行整体矫正，使得表达准确，主要是同音字，错别字，不做额外的增加跟删减，只做替换!比如有些突然的词’有灵有爪‘，应该是有零有整
    # 5。基于上面优化的结果，如果 SRT 文本中存在语义错误、口误或成语错误，请进行修正。不做额外的增加跟删减，只做替换!对于 SRT 文本中出现的明显语义错误或口误（例如“有灵有爪”应为“有零有整”），请根据上下文和常识进行修正。（仅针对未进行 Word 修正的内容）

    # 1. 根据 Word 文档内容，修正字幕文本中的错别字、同音字或专有名词。若修正基于 Word 文档，请在修改报告中标注“参考 Word 修正”。  
    # 2. 如果字幕文本存在与语义不符的错误，请修正，并在修改报告中标注“gpt语义修正”。  
    # 3. 保持口语特征和语气词，不能删除一整句话，仅做必要修正。
    # 4. 不能额外添加一整句话

    # === 构造 GPT prompt ===
    prompt = f"""
    你是一个字幕校对助手。  
    输入一（字幕文本）：{srt_text_for_gpt1}  
    输入二（Word 文档参考内容）：{word_text}  


    任务要求：

    1. 专有名词严格匹配（基于 Word）：
       - 所有 SRT 中出现的专有名词，必须与 Word 文档一致。
       - 严格按照 Word 文档拼写替换，不允许自由改写或替换为近音字。
       - 修改报告中标注来源为“参考 Word 修正”。

    2. 错别字和语义修正（仅针对未被 Word 修正部分）：
       - 对 SRT 中尚未经过 Word 修正的部分，检查并修正错别字、语义错误、口误或成语错误。
       - 修正应局部化、必要性原则：
         - 不能删除整句话
         - 不能额外添加整句话
         - 只修改错误的字、词或短语
       - 修改报告中标注来源为“语义修正”。

    3. 保持原口语风格：
       - SRT 来自语音转录，应尽量保留口语化表达和语气词。
       - 避免大段删减或重写，仅做必要的修正。

    输出：  
    A. 完整优化后的字幕文本（仅对应输入一）  
    B. 修改报告（表格形式，包含：行号 | 原文 | 修改后 | 修改来源 | 修改原因）  
    """


    # === 调用 GPT ===
    response = client.chat.completions.create(
        model="gpt-3.5-turbo-16k",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )



    output = response.choices[0].message.content



    all_text, all_reports = [], []

    if "修改报告" in output:
        text_part, report_part = output.split("修改报告", 1)
        # 清理字幕文本
        cleaned_text = clean_gpt_subtitle_text(text_part)
        all_text.extend(cleaned_text)

        # 处理报告，只在有实际改动时才添加
        report_content = report_part.strip()
        if report_content and len(report_content) > 5 and not report_content.lower().startswith("无修改"):
            all_reports.append("修改报告" + report_content)



    gpttext=all_text[0]

    # optimized_text, merged_report = process_in_chunks(srt_text_for_gpt, word_text, client)

    a=1

    # prompt = f"""
    # 你是一个字幕校对助手。  
    # 我会给你两个输入：  
    # - 输入一：SRT 字幕文件的完整文本内容（变量：srt_text_for_gpt）  
    # - 输入二：Word 文档的参考内容（变量：word_text）  

    # 任务要求：  
    # 1. 根据 Word 文档（word_text）中的内容，检查并修正 SRT 文本（srt_text_for_gpt）中的错别字、同音字或专有名词。若修正基于 Word 文档，请在修改报告中标注“参考 Word 修正”。  
    # 2. 如果 SRT 文本中存在与上下文语义不符的错误（例如“乌龟是一种数”应为“乌龟是一种属”），请直接修正，并在修改报告中标注“gpt语义修正”。  
    # 3. SRT 文本来自语音转录，请尽量保持口语特征和语气词，避免大段删减或重写，仅做必要修正。  

    # 输出要求：  
    # A. 完整优化后的 SRT 文件文本  
    # B. 修改报告（表格形式），格式如下：  

    # 行号 | 原文 | 修改后 | 修改来源 | 修改原因  

    # 参考文档：{word_text}  
    # 字幕文本：{srt_text_for_gpt}  
    # """

    # # === 调用 GPT ===
    # response = client.chat.completions.create(
    #     model="gpt-4o-mini",

    #     messages=[{"role": "user", "content": prompt}],
    #     temperature=0
    # )

    # output = response.choices[0].message.content

    # # === 拆分 GPT 输出 ===
    # if "修改报告" in output:
    #     optimized_text, report = output.split("修改报告", 1)
    #     optimized_text_lines = []
    #     for line in output.splitlines():
    #         line = line.strip()
    #         if line == "" or line.startswith("A.") or line.startswith("完整优化后的 SRT"):
    #             continue
    #         optimized_text_lines.append(line)
    #     optimized_text = optimized_text_lines
    #     report = "修改报告" + report.strip()
    # else:
    #     # 同样去掉标题行
    #     optimized_text_lines = []
    #     for line in output.splitlines():
    #         line = line.strip()
    #         if line == "" or line.startswith("A.") or line.startswith("完整优化后的 SRT"):
    #             continue
    #         optimized_text_lines.append(line)
    #     optimized_text = optimized_text_lines
    #     report = "⚠️ GPT 没有单独输出修改报告，请检查 Prompt。"

    # # === 将 GPT 返回文字合并回原 SRT 时间戳 ===
    # for seg, new_text in zip(srt_segments, optimized_text):
    #     seg['text'] = new_text.strip()

    # # === 保存结果 ===
    # write_srt(optimized_srt_file, srt_segments)
    # write_report(report_file, report)

    # print(f"优化后的字幕已保存：{optimized_srt_file}")
    # print(f"优化报告已保存：{report_file}")

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
