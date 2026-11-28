"""Batch correction with local before/after comparisons."""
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



def clean_text(text: str) -> str:
    # 去掉所有标点和空格（中英文）
    return re.sub(r"[^\w\u4e00-\u9fff]", "", text)



def generate_change_table(text1, text2):
    sm = SequenceMatcher(None, text1, text2)
    changes = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            changes.append((text1[i1:i2], text2[j1:j2]))
        elif tag == "delete":
            changes.append((text1[i1:i2], ""))
        elif tag == "insert":
            changes.append(("", text2[j1:j2]))
    return changes



def write_diff_report(changes, report_path="对比报告.txt"):
    """
    将 changes 列表写入 Markdown 格式的对比报告文件
    changes: [(原文, 新文), ...]
    """
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("### 修改报告（忽略标点和空格）\n\n")
        f.write("| 原文内容 | 修正后内容 |\n")
        f.write("|----------|------------|\n")
        for orig, new in changes:
            f.write(f"| {orig} | {new} |\n")



def compare_and_report(seg_a, seg_b, report_path):
    """
    对比两个 SRT 段落（seg_a vs seg_b），忽略标点符号和空格，生成差异报告
    seg_a, seg_b: [{'index':..., 'start':..., 'end':..., 'text':...}, ...]
    report_path: 输出报告路径
    """
    # 拼接文本
    text_a = "".join(seg["text"].replace("\n", "") for seg in seg_a)
    text_b = "".join(seg["text"].replace("\n", "") for seg in seg_b)

    # 清理标点和空格
    text_a_clean = clean_text(text_a)
    text_b_clean = clean_text(text_b)

    # 生成对比表
    changesdiff = generate_change_table(text_a_clean, text_b_clean)

    # 写报告
    write_diff_report(changesdiff, report_path)

    print(f"📄 已生成对比报告: {report_path}")


# === 批处理逻辑 ===
def batch_optimize(root_folder, api_key):
    for dirpath, _, filenames in os.walk(root_folder):
        for file in filenames:
            if file.lower().endswith(".srt") and "sentence" in file:
                srt_path = os.path.join(dirpath, file)
                srt_files = [f for f in filenames if f.lower().endswith(".srt")]
                final_srt_files = [f for f in srt_files if "最终" in f]
                finsrt_path = os.path.join(dirpath, final_srt_files[0])
                # 找同目录下的 docx
                docx_files = [f for f in filenames if f.lower().endswith(".docx")]
                if not docx_files:
                    print(f"⚠️ 未找到 {srt_path} 对应的 Word 文档，跳过")
                    continue
                word_path = os.path.join(dirpath, docx_files[0])  # 默认取第一个

                print(f"处理字幕: {srt_path}")
                print(f"参考文档: {word_path}")

                srt_segments = read_srt(srt_path)
                finsrt_segments=read_srt(finsrt_path)
                word_text = read_word(word_path)

                ### 原始对比
                compare_and_report(srt_segments, finsrt_segments, os.path.join(dirpath, '原始对比报告.txt'))

                # updatesrt = "".join(seg["text"].replace("\n", "") for seg in srt_segments)
                # finalupdatesrt="".join(seg["text"].replace("\n", "") for seg in finsrt_segments)
                # updatesrt_clean = clean_text(updatesrt)
                # finalupdatesrt_clean = clean_text(finalupdatesrt)
                # changesdiff = generate_change_table(updatesrt_clean, finalupdatesrt_clean)
                # write_diff_report(changesdiff,os.path.join(dirpath, '原始对比报告.txt') )

                
                ###
                srt_text_for_gpt = "\n".join(seg["text"] for seg in srt_segments)
                srt_text_for_gpt1 = total_text(srt_text_for_gpt)

                output = simple_subtitle_correction(
                    srt_text_for_gpt1, word_text, api_key
                )
                if not output:
                    continue

                subtitle, report = parse_output(output)
                changes_list = parse_change_report_to_list(report)
                srt_segmentsupd = apply_changes_to_srt(srt_segments, changes_list)

                # 输出文件
                base, ext = os.path.splitext(srt_path)
                optimized_srt_file = f"{base}_优化{ext}"
                report_file = f"{base}_优化报告.txt"

                write_srt(optimized_srt_file, srt_segmentsupd)
                write_report(report_file, report)


                print(f"✅ 已输出: {optimized_srt_file}, {report_file}")
                ### 优化对比
                compare_and_report(srt_segmentsupd, finsrt_segments, os.path.join(dirpath, '优化对比报告.txt'))

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
