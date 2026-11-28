"""A formatting cleanup with an unwanted side effect."""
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

from difflib import SequenceMatcher


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global OpenAI, docx, httpx, requests
    import docx  

    import requests

    import httpx

    from openai import OpenAI



def remove_sentence_punct_and_space(text):
    """
    去掉文本中的常用中英文句子标点符号以及所有空白字符
    中文标点：，。？！；：、
    英文标点：, . ! ? ; :
    空白字符：空格、制表符、换行等
    """
    # []内列出所有需要去掉的标点
    pattern = r"[，。？！；：、,\.!\?;:\s]"
    return re.sub(pattern, "", text)


def apply_changes_to_srt(srt_segments, changes_list):
    """
    根据 changes_list 修改 srt_segments 的 text。
    srt_segments: [{'index':..., 'start':..., 'end':..., 'text':...}, ...]
    changes_list: [{'orig':..., 'new':...}, ...]
    """
    for seg in srt_segments:
        orig_text = seg['text']
        new_text = orig_text
        for change in changes_list:
            if change['orig'] in new_text:
                new_text = new_text.replace(change['orig'], change['new'])
        # 如果有修改，打印变化
         # 去掉标点和空格
        new_text_clean = remove_sentence_punct_and_space(new_text)
        if new_text != orig_text:
            print(f"原文: {orig_text}\n修改后: {new_text}\n---")
            # seg['text'] = new_text
        seg['text'] = new_text_clean
    return srt_segments

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
