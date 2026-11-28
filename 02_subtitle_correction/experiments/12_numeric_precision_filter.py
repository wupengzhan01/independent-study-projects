"""Filter numeric-precision suggestions."""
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


# def parse_change_report_to_list(report_text):
#     """
#     解析 GPT 的修改报告表格，返回 list of dict
#     每条 dict 包含 'orig' 和 'new'
#     """
#     changes = []
#     # 匹配 | 序号 | 原文 | 修正后 | ... |
#     pattern = r'\|\s*\d+\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|'
#     matches = re.findall(pattern, report_text)
#     for orig, new in matches:
#         changes.append({"orig": orig, "new": new})
#     return changes
def parse_change_report_to_list(report_text):
    """
    解析 GPT 的修改报告表格，返回 list of dict
    每条 dict 包含 'orig' 和 'new'
    备注中含有"数字精确化"则不加入到changes中
    """
    changes = []
    # 匹配完整的表格行，捕获所有列
    pattern = r'\|\s*(\d+)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|'
    matches = re.findall(pattern, report_text)
    
    for match in matches:
        _, orig, new, _, remark = match
        # 检查备注中是否包含"数字精确化"
        if "数字精确化" not in remark.strip():
            changes.append({"orig": orig.strip(), "new": new.strip()})
    
    return changes


def simple_subtitle_correction(srt_text, word_text, api_key):
    """
    简化的字幕校对函数（不使用工具调用）
    """
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    prompt = f"""
你是一个专业的字幕校对助手，将根据提供的字幕文本（SRT）和参考 Word 文档进行精准校对和智能建议。

# 输入信息
字幕文本（SRT）：{srt_text}
Word 文档参考内容：{word_text}

任务要求：
1. 专有名词严格匹配（基于 Word）：
   - 所有 SRT 中出现的专有名词，必须与 Word 文档一致。
   - 严格按照 Word 文档拼写替换，不允许自由改写。
   - 修改报告中标注来源为“参考 Word 修正”。
   - 对 SRT 中尚未经过 Word 修正的部分，检查并修正错别字、语义错误、口误或成语错误。
   - 对 SRT 中尚未经过 Word 修正的部分，重点检查同音字错误。
     - 例如：我的Word内容是“霉霉”，但我的SRT文件是“梅梅”。则需要将SRT改成“霉霉”。
     - 例如：我的Word内容是“抵销”，但我的SRT文件是“抵消”。则需要将SRT改成“抵销”。
2. 错别字和语义修正（仅针对未被 Word 修正部分）：
   - 对 SRT 中尚未经过 Word 修正的部分，检查并修正错别字、语义错误、口误或成语错误。
   - 对 SRT 中尚未经过 Word 修正的部分，重点检查同音字错误。
     - 例如：我的Word内容是“霉霉”，但我的SRT文件是“梅梅”。则需要将SRT改成“霉霉”。
     - 例如：我的Word内容是“抵销”，但我的SRT文件是“抵消”。则需要将SRT改成“抵销”。
   - 对 SRT 中尚未经过 Word 修正的部分，进行语义分析，检测漏字情况。
   - Word可能存在括号的内容，当时SRT文件中可能没有出现，你也可帮我新增SRT的内容。
     - 例如：我的Word内容是“猴子（Monkey）”，但我的SRT文件是“猴子”。则需要将SRT改成“猴子（Monkey）”
   - 若SRT文件中的数字存在逗号形式，则需要删除逗号。也就是采用中文形式的数字表达。
     - 例如：“8,000元”则需要改成“8000元”（仅删除逗号）；
     - 例如：Word文档是“3.5”，我的SRT文件是“三点五”或者“四”，则需要将SRT改成3.5；
     - 例如：若SRT文件中出现了“百分之X”，而Word文档中是“X%”，则需要将SRT改成“X%”。
   - 修正应局部化、必要性原则：
     - 不能删除整句话
     - 不能额外添加整句话
     - 只修改错误的字、词或短语
     - 漏字情况最多只能添加两个中文字符
   - 修改报告中标注来源为“语义修正”。
3. 不需要修正数字的表达：
   - 只需要对数字进行审核，不需要修改。因为我的SRT文件是口语化，有些地方不会把数字读的那么精确，可能读了有一个大概范围。这些情况都是可以接受的范围。
     - 例如：Word文档是“6900”，我的SRT文件是“大约7000”，或者“7000”。在范围附近的，都是可以接受的。但要是SRT文件是8000或者10000，这种情况要给出修改建议；
     - 例如：若SRT文件中出现了“6%-7%”，而Word文档中是“6.3%”，这些情况都是可以接受的范围，不需要修改。
   - 请严格遵守以上数字表达规则，尤其不要将口语化的范围数字（如“6%-7%”）修改为精确数字（如“6.3%”），除非原字幕明显错误。
4. 保持原口语风格：
   - SRT 来自语音转录，应尽量保留口语化表达和语气词。
   - 避免大段删减或重写，仅做必要的修正。

输出：  
A. 完整优化后的字幕文本：以### A\. 完整优化后的字幕文本\n为开头
B. 修改报告（表格形式，修改报告的原文控制在一句话以内，或者两三个词,如果涉及数字精确化，则在备注中标记为"数字精确化"），格式如下:

###B\. 修改报告.
| 序号 | 原文内容 | 修正后内容 | 修改类型 | 备注 |
"""
    
    
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            #max_tokens=8000
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"API调用错误: {e}")
        return None

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
