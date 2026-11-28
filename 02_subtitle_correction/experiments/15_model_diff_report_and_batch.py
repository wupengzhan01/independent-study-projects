"""Try model-generated comparison reports around batch correction."""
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



def generate_text_diff_report(ortext, finaltext, api_key, report_path):
    """
    调用 GPT 生成 ortext 和 finaltext 的修改对比报告，并写入文件
    """
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    
    prompt = f"""
你是一个文本对比助手，需要根据提供的原始文本和最终文本生成修改报告。

# 输入
原始文本：
{ortext}

最终文本：
{finaltext}

# 任务要求
1. 比较两个文本的差异，找出所有被修改、删除或新增的内容。
2. 输出为表格形式，每条修改记录包含：
   - 序号
   - 原文内容（如果是新增，则为空）
   - 修改后内容（如果是删除，则为空）
   - 修改类型：修改/删除/新增
3. 忽略标点符号和空格的不同，仅针对实际文字的修改。
4. 保持原文顺序，尽量使表格简洁可读。

# 输出示例：
| 序号 | 原文内容 | 修改后内容 | 修改类型 |
| 1 | 原文片段 | 新文本片段 | 修改 |
| 2 | 原文片段 |  | 删除 |
| 3 |  | 新文本片段 | 新增 |
"""
    
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        report_text = response.choices[0].message.content

        # 写入报告文件
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)

        print(f"✅ 修改报告已生成: {report_path}")
        return report_text
    
    except Exception as e:
        print(f"API调用错误: {e}")
        return None


# === 批处理逻辑 ===

def batch_optimize(root_folder, api_key,do_diff=True):
    for dirpath, _, filenames in os.walk(root_folder):
        for file in filenames:
            # if file.lower().endswith(".srt") and "sentence" in file:
            #     srt_path = os.path.join(dirpath, file)
            if file.lower().endswith(".srt") and "sentence" in file and "_优化" not in file.lower():
                srt_path = os.path.join(dirpath, file)
                base, ext = os.path.splitext(srt_path)
                optimized_srt_file = f"{base}_优化{ext}"
                
                # 如果已经存在优化文件，则跳过
                if os.path.exists(optimized_srt_file):
                    print(f"⚠️ 已存在优化文件 {optimized_srt_file}，跳过 {srt_path}")
                    continue

                srt_files = [f for f in filenames if f.lower().endswith(".srt")]
                final_srt_files = [f for f in srt_files if "最终" in f]

                finsrt_segments = None
                if do_diff:
                    if final_srt_files:
                        finsrt_path = os.path.join(dirpath, final_srt_files[0])
                        finsrt_segments = read_srt(finsrt_path)
                    else:
                        print(f"⚠️ 未找到 包含“最终”的SRT文件")



                # 找同目录下的 docx
                docx_files = [f for f in filenames if f.lower().endswith(".docx")]
                if not docx_files:
                    print(f"⚠️ 未找到 {srt_path} 对应的 Word 文档，跳过")
                    continue
                word_path = os.path.join(dirpath, docx_files[0])  # 默认取第一个

                print(f"处理字幕: {srt_path}")
                print(f"参考文档: {word_path}")

                srt_segments = read_srt(srt_path)
                word_text = read_word(word_path)

                ### 原始对比
                if do_diff:
                    generate_text_diff_report(srt_segments, finsrt_segments,api_key, os.path.join(dirpath, '原始对比报告.txt'))
                # compare_and_report(srt_segments, finsrt_segments, os.path.join(dirpath, '原始对比报告.txt'))

                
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
                if do_diff:
                    generate_text_diff_report(srt_segmentsupd, finsrt_segments,api_key, os.path.join(dirpath, '优化对比报告.txt'))

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
