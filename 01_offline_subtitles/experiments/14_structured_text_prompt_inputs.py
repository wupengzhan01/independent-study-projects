"""Structured, plain-text and prompt-based audio inputs."""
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

venv_python = sys.executable
word_file = os.environ.get("PODCAST_REFERENCE_DOCX", "input/reference.docx")

# 角色映射
# speaker_map = {
#     "voice_a": "Speaker A",
#     "voice_b": "Speaker B"
# }

speaker_map = json.loads(os.environ.get("PODCAST_SPEAKER_MAP_JSON", "{}"))


def getnlptext(word_file, speaker_map):
    """
    从 Word 文档中解析文本内容，并根据 speaker_map 映射角色名称。
    
    参数:
        word_file (str): Word 文档路径。
        speaker_map (dict): 角色名称映射字典，格式为 {key: name}。
    
    返回:
        list: 包含解析结果的列表，格式为 [{"speaker": key, "text": content}, ...]。
    """
    if not word_file or not speaker_map:
        raise ValueError("word_file 和 speaker_map 不能为空")
    
    # 反转 speaker_map 为 {name: key} 以提高查找效率
    reversed_speaker_map = {v: k for k, v in speaker_map.items()}
    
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
            # 根据 reversed_speaker_map 查找 key
            if speaker_name in reversed_speaker_map:
                nlp_texts.append({"speaker": reversed_speaker_map[speaker_name], "text": content})
            else:
                print(f"警告: 未找到匹配的角色名称: {speaker_name}")
        else:
            print(f"警告: 段落格式不符合要求: {text}")
    return nlp_texts

def main():
    _prepare_historical_dependencies()

    nlp_texts =getnlptext()
    nlp_texts = _load_dialogue_json()

    # 合并成单条 input_text
    input_text = ""
    for item in nlp_texts:
        speaker_name = speaker_map.get(item["speaker"], "未知")
        input_text += f"{speaker_name}：{item['text']}\n\n"
    # prompt_text="按照以下文本，对文本进行口语润色，可做适当扩展："+input_text
    prompt_text="按照以下文本，可做适当扩展对文本进行语润色。请注意，我的文本是AB角色的对话。你在生成博客的时候，尽量维持现有AB角色的对话内容，只能是每个角色的说话内容中，适当增加一点点的内容，但也不要大改内容，要是没有需要增加的，也可以保留现有的内容。"+input_text

    # 需要传入的参数
    appid = os.environ.get("PODCAST_APP_ID", "")
    access_token = os.environ.get("PODCAST_ACCESS_TOKEN", "")
    action = "3"
    encoding = "mp3"
    use_head_music = 'False'
    speaker_info = {"random_order": True}

    # 拼接命令、
    ## action 3
    cmd = [
        venv_python, os.environ.get("PODCAST_SDK_SCRIPT", "vendor/podcasts.py"),
        "--appid", appid,
        "--access_token", access_token,
        "--action", action,
        "--nlp_texts", json.dumps(nlp_texts, ensure_ascii=False),
        # "--encoding", encoding,
        # "--use_head_music", 'false',
        # "--speaker_info", json.dumps(speaker_info)
    ]
    # cmd = [
    #     venv_python, os.environ.get("PODCAST_SDK_SCRIPT", "vendor/podcasts.py"),
    #     "--appid", appid,
    #     "--access_token", access_token,
    #     "--action", "4",
    #     "--prompt_text", json.dumps(prompt_text, ensure_ascii=False)
    #     # "--encoding", encoding,
    #     # # "--use_head_music", use_head_music,
    #     # "--speaker_info", json.dumps(speaker_info)
    # ]


    # cmd = [
    #     venv_python, os.environ.get("PODCAST_SDK_SCRIPT", "vendor/podcasts.py"),
    #     "--appid", appid,
    #     "--access_token", access_token,
    #     "--action", "0",  ## 使用字符
    #     "--text",  json.dumps(input_text, ensure_ascii=False),   ## 只能用text ！！！
    #     # "--encoding", encoding,
    #     # # "--use_head_music", use_head_music,
    #     # "--speaker_info", json.dumps(speaker_info)
    # ]
    # cmd = [ 
    #     # venv_python,
    #     venv_python, os.environ.get("PODCAST_SDK_SCRIPT", "vendor/podcasts.py"),
    #     "--appid", appid,
    #     "--access_token", access_token,
    #     "--text",  os.environ.get("PODCAST_TOPIC", "") 
    #     # "--action", action,
    #     # "--nlp_texts", json.dumps(nlp_texts, ensure_ascii=False),
    #     # "--encoding", encoding,
    #     # # "--use_head_music", use_head_music,
    #     # "--speaker_info", json.dumps(speaker_info)
    # ]
    # 执行命令
    print("Request prepared; credentials and dialogue are not printed.")
    subprocess.run(cmd)

def historical_entry():
    main()

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
