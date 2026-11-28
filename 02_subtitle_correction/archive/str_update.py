"""The earlier whole-subtitle rewrite trial from str_update.py."""
import argparse
import os
from pathlib import Path


def rewrite(client, srt_text, word_text):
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
    response = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}], temperature=0)
    output = response.choices[0].message.content
    if "修改报告" in output:
        subtitle, report = output.split("修改报告", 1)
        return subtitle.strip(), "修改报告" + report.strip()
    return output.strip(), "No separate edit report was returned."


def main():
    parser = argparse.ArgumentParser(description="Original full-input rewrite experiment")
    parser.add_argument("srt", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from openai import OpenAI
    if args.output.exists():
        parser.error("Choose a new output path.")
    key = os.environ.get("LLM_API_KEY")
    if not key:
        parser.error("Set LLM_API_KEY.")
    client = OpenAI(api_key=key, base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"))
    if args.reference.suffix.lower() == ".docx":
        from docx import Document
        reference = "\n".join(p.text for p in Document(args.reference).paragraphs)
    else:
        reference = args.reference.read_text(encoding="utf-8")
    subtitle, report = rewrite(client, args.srt.read_text(encoding="utf-8"), reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(subtitle, encoding="utf-8")
    args.output.with_suffix(".report.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
