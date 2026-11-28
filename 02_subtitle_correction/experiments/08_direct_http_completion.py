"""Try a direct HTTP completion request."""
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
    global docx, httpx, requests
    import docx  

    import requests

    import httpx




def call_deepseek_api_for_subtitle_check(srt_text, word_text, api_key):
    """
    调用 DeepSeek API 进行字幕校对
    
    参数:
    srt_text: 字幕文本
    word_text: Word文档参考内容
    api_key: DeepSeek API密钥
    
    返回:
    API的响应结果
    """
    
    # 构建prompt
    prompt = f"""
你是一个字幕校对助手。  
输入一（字幕文本）：{srt_text}  
输入二（Word 文档参考内容）：{word_text}  

任务要求：

1. 专有名词严格匹配（基于 Word）：
   - 所有 SRT 中出现的专有名词，必须与 Word 文档一致。
   - 严格按照 Word 文档拼写替换，不允许自由改写或替换为近音字。
   - 修改报告中标注来源为"参考 Word 修正"。

2. 错别字和语义修正（仅针对未被 Word 修正部分）：
   - 对 SRT 中尚未经过 Word 修正的部分，检查并修正错别字、语义错误、口误或成语错误。
   - 修正应局部化、必要性原则：
     - 不能删除整句话
     - 不能额外添加整句话
     - 只修改错误的字、词或短语
   - 修改报告中标注来源为"语义修正"。

3. 保持原口语风格：
   - SRT 来自语音转录，应尽量保留口语化表达和语气词。
   - 避免大段删减或重写，仅做必要的修正。

输出：  
A. 完整优化后的字幕文本（仅对应输入一）  
B. 修改报告（表格形式，包含：行号 | 原文 | 修改后 | 修改来源 | 修改原因）  
"""
    
    # API端点
    url = "https://api.deepseek.com/v1/chat/completions"
    
    # 请求头
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    # 请求体
    payload = {
        "model": "deepseek-chat",  # 根据实际情况选择模型
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.1,  # 低温度以获得更确定的输出
        "max_tokens": 4000   # 根据需要调整
    }
    
    try:
        # 发送请求
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        response.raise_for_status()  # 检查请求是否成功
        
        # 解析响应
        result = response.json()
        return result
        
    except requests.exceptions.RequestException as e:
        print(f"API请求错误: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        return None

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
