"""Constrain model edits to local corrections."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher

## 有问题的话执行
# pip install --upgrade python-docx openai-whisper openai
import os

import json

import re

import difflib


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global OpenAI, docx, httpx, requests
    import docx  

    import requests

    import httpx

    # 任务要求：
    # 1. 专有名词严格匹配Word文档
    # 2. 修正错别字和语义错误  
    # 3. 保持原口语风格


    # 任务要求：

    # 1. 专有名词严格匹配（基于 Word）：
    #    - 所有 SRT 中出现的专有名词，必须与 Word 文档一致。
    #    - 严格按照 Word 文档拼写替换，不允许自由改写或替换为近音字。
    #    - 修改报告中标注来源为“参考 Word 修正”。
    #    - 对于

    # 2. 错别字和语义修正（仅针对未被 Word 修正部分）：
    #    - 对 SRT 中尚未经过 Word 修正的部分，检查并修正错别字、语义错误、口误或成语错误。
    #    - 对 SRT 中尚未经过 Word 修正的部分，进行语义分析，检测漏字情况。使得语意表达准确
    #    - 修正应局部化、必要性原则：
    #      - 不能删除整句话
    #      - 不能额外添加整句话
    #      - 只修改错误的字、词或短语
    #      - 漏字情况最多只能添加两个中文字符
    #    - 修改报告中标注来源为“语义修正”。


    from openai import OpenAI


def simple_subtitle_correction(srt_text, word_text, api_key):
    """
    简化的字幕校对函数（不使用工具调用）
    """
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    prompt = f"""
你是一个字幕校对助手。  
输入一（字幕文本）：{srt_text}  
输入二（Word 文档参考内容）：{word_text}  



任务要求：

1. 专有名词严格匹配（基于 Word）：
   - 所有 SRT 中出现的专有名词，必须与 Word 文档一致。
   - 严格按照 Word 文档拼写替换，不允许自由改写。
   - 对于字幕文本中出现的人名，若能在Word中找到对应参考，则严格按照 Word 替换，特别是字幕文本是中文人名（外国人），word中出现该外国人的英文名字。
   - Word可能存在括号的内容，当时SRT文件中可能没有出现，你也可帮我新增SRT的内容。比如：我的Word内容是“猴子（Monkey）”，但我的SRT文件是“猴子”。则需要将SRT改成“猴子（Monkey）”
   - 无需进行数字精确化，只需要进行审核就好。字幕文本是口语化的，不可能把数字读的那么精确，只需要大概即可，无需按照word文档进行精确的数字替换
   - 修改报告中标注来源为“参考 Word 修正”。
2. 错别字和语义修正（仅针对未被 Word 修正部分）：
   - 对 SRT 中尚未经过 Word 修正的部分，检查并修正错别字、语义错误、口误或成语错误。
   - 对 SRT 中尚未经过 Word 修正的部分，进行语义分析，检测漏字情况。
   - 若SRT文件中的数字存在逗号形式，则需要删除逗号。比如：“8,000元”则需要改成“8000元”，（仅删除逗号）
   - 修正应局部化、必要性原则：
     - 不能删除整句话
     - 不能额外添加整句话
     - 只修改错误的字、词或短语
     - 漏字情况最多只能添加两个中文字符
   - 修改报告中标注来源为“语义修正”。

3. 保持原口语风格：
   - SRT 来自语音转录，应尽量保留口语化表达和语气词。
   - 避免大段删减或重写，仅做必要的修正。


输出：  
A. 完整优化后的字幕文本：以### A\. 完整优化后的字幕文本\n为开头
B. 修改报告（表格形式，修改报告的原文控制在一句话以内，或者两三个词），格式如下:

###B\. 修改报告.
| 序号 | 原文内容 | 修正后内容 | 修改类型 | 备注 |
"""
    
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=8000
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"API调用错误: {e}")
        return None

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
