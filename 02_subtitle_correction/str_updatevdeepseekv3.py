"""Correct SRT terminology with a reference article and a text change report."""
import os
import re
import difflib
from difflib import SequenceMatcher


def create_client(api_key=None):
    from openai import OpenAI
    key = api_key or os.environ.get("LLM_API_KEY")
    if not key:
        raise ValueError("Set LLM_API_KEY before requesting a model response.")
    return OpenAI(api_key=key, base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com"))


def read_word(path):
    import docx
    doc = docx.Document(path)
    text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    return text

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

def write_srt(path, segments):
    with open(path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(f"{seg['index']}\n")
            f.write(f"{seg['start']} --> {seg['end']}\n")
            f.write(f"{seg['text']}\n\n")

def write_report(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def parse_output(output):
    """Accept the A/B section headings used by the correction prompts."""
    match = re.search(r"(?m)^\s*###?\s*B\s*\\?[.．]?[ \t]*修改报告[^\n]*", output)
    if match is None:
        raise ValueError("Model response has no edit-report heading.")
    subtitle = output[:match.start()]
    subtitle = re.sub(r"^\s*###?\s*A\s*[.．]?[^\n]*", "", subtitle).strip()
    return subtitle, output[match.end():].strip()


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
        if line.startswith("A.") or line.startswith("完整优化后的字幕文本") or line.startswith("B.") or line.startswith("修改报告（表格形式）"):
            continue
        cleaned.append(line)
    return cleaned

def split_text_with_numbers(text):
    # 匹配数字（包含小数点和千分位逗号，中英文都支持）
    num_pattern = r'\d+(?:[.,，．]\d+)*'
    numbers = []

    # 用 re.sub 回调替换成占位符，防止冲突
    def repl(m):
        idx = len(numbers)
        numbers.append(m.group())
        return f"__NUM{idx}__"

    new_text = re.sub(num_pattern, repl, text)

    # 按中英文标点切分（排除 . 和 ，在数字里的情况）
    parts = re.split(r'([。！？；；,.!?;，])', new_text)

    # 合并标点并还原数字
    sentences = []
    for i in range(0, len(parts), 2):
        seg = parts[i].strip()
        punct = parts[i+1] if i+1 < len(parts) else ""
        if seg:
            # 还原占位符
            for idx, num in enumerate(numbers):
                seg = seg.replace(f"__NUM{idx}__", num)
            sentences.append(seg + punct)

    return sentences

def extract_text_and_numbers(text):
    """提取文本和数字列表"""
    numbers = re.findall(r'\d{1,3}(?:[,，]\d{3})*|\d+', text)
    text_only = re.sub(r'\d{1,3}(?:[,，]\d{3})*|\d+', '', text)
    return text_only.strip(), numbers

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

def apply_changes_to_srt(srt_segments, changes_list, normalize=False):
    """
    根据 changes_list 修改 srt_segments 的 text。
    srt_segments: [{'index':..., 'start':..., 'end':..., 'text':...}, ...]
    changes_list: [{'orig':..., 'new':...}, ...]
    Punctuation and spacing are preserved by default. Set normalize=True
    to strip punctuation and whitespace from all cues.
    """
    for seg in srt_segments:
        orig_text = seg['text']
        new_text = orig_text
        for change in changes_list:
            if change['orig'] in new_text:
                new_text = new_text.replace(change['orig'], change['new'])
        # 如果有修改，打印变化
         # 去掉标点和空格
        new_text_clean = remove_sentence_punct_and_space(new_text) if normalize else new_text
        if new_text != orig_text:
            print(f"原文: {orig_text}\n修改后: {new_text}\n---")
            # seg['text'] = new_text
        seg['text'] = new_text_clean
    return srt_segments

def align_subtitles(srt_segments, optimized_subtitles, window=6, show_changes=True):
    """
    用优化后的字幕替换原始srt_segments中的text
    - 依据text的开头和结尾去匹配optimized_subtitles中的句子
    - 匹配成功则替换，否则保持不变
    - 如果 show_changes=True，会在屏幕打印修改报告
    """
    new_segments = []
    changes = []

    for seg in srt_segments:
        orig_text = seg["text"]
        replaced_text = orig_text  # 默认不变

        if not orig_text.strip():
            new_segments.append(seg)
            continue

        # 取前后若干字符作为匹配窗口
        start_key = orig_text[:window]
        end_key = orig_text[-window:]

        # 在优化后的字幕里找候选
        for opt in optimized_subtitles:
            if opt.startswith(start_key) and opt.endswith(end_key):
                replaced_text = opt
                break

        # 如果有变化，记录下来
        if replaced_text != orig_text:
            changes.append({
                "index": seg["index"],
                "original": orig_text,
                "updated": replaced_text
            })

        # 更新segment
        new_segments.append({
            "index": seg["index"],
            "start": seg["start"],
            "end": seg["end"],
            "text": replaced_text
        })

    # 屏幕输出变化报告
    if show_changes and changes:
        print("\n=== 修改报告 ===")
        for c in changes:
            print(f"行 {c['index']} | 原文: {c['original']} | 修改后: {c['updated']}")

    return new_segments, changes

def simple_subtitle_correction(srt_text, word_text, api_key):
    """
    简化的字幕校对函数（不使用工具调用）
    """
    client = create_client(api_key)
    
    prompt = f"""
你是一个专业的字幕校对助手，将根据提供的字幕文本（SRT）和参考 Word 文档进行精准校对和智能建议。

# 输入信息
字幕文本（SRT）：{srt_text}
Word 文档参考内容：{word_text}

1. 专有名词严格匹配（基于 Word）：
   - 所有 SRT 中出现的专有名词，必须与 Word 文档一致。
   - 严格按照 Word 文档拼写替换，不允许自由改写。
   - 修改报告中标注来源为“参考 Word 修正”。

2. 错别字和语义修正（仅针对未被 Word 修正部分）：
   - 对 SRT 中尚未经过 Word 修正的部分，检查并修正错别字、语义错误、口误或成语错误。
   - 对 SRT 中尚未经过 Word 修正的部分，进行语义分析，检测漏字情况。使得语意表达准确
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
A. 完整优化后的字幕文本：以### A. 完整优化后的字幕文本\n为开头
B. 修改报告
修改报告有以下要求：
1.表格形式，修改报告的原文控制在一句话以内或者两三个词。
2.如果涉及数字精确化，则在备注中标记为"数字精确化"。
3.修改部分不能包含有逗号内容，如果有则将逗号内容拆分，分别输出拆分后，对应的原文跟修改内容

修改报告格式如下:

###B. 修改报告.
| 序号 | 原文内容 | 修正后内容 | 修改类型 | 备注 |
"""
    
    
    try:
        response = client.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "deepseek-chat"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            #max_tokens=8000
        )
        
        return response.choices[0].message.content
        
    except Exception as e:
        print(f"API调用错误: {e}")
        return None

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

def generate_text_diff_report(ortext, finaltext, api_key, report_path):
    """
    调用 GPT 生成 ortext 和 finaltext 的修改对比报告，并写入文件
    """
    client = create_client(api_key)
    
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
            model=os.environ.get("LLM_MODEL", "deepseek-chat"),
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

def batch_optimize(root_folder, api_key,do_diff=False):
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
                if do_diff and finsrt_segments is not None:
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
                if do_diff and finsrt_segments is not None:
                    generate_text_diff_report(srt_segmentsupd, finsrt_segments,api_key, os.path.join(dirpath, '优化对比报告.txt'))

def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Reference-guided subtitle correction")
    parser.add_argument("input", type=Path, help="Input SRT")
    parser.add_argument("--reference", type=Path, help="Reference DOCX or UTF-8 text")
    parser.add_argument("--response", type=Path, help="Use a saved response instead of an API call")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report_path = args.output.with_suffix(".report.txt")
    if (args.output.exists() or report_path.exists()) and not args.overwrite:
        parser.error("Output exists. Use --overwrite to replace it.")
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output path.")
    if not args.response and not args.reference:
        parser.error("Provide --reference for a model call, or --response for an offline run.")
    segments = read_srt(args.input)
    if not segments:
        parser.error("No subtitle entries found.")
    original_timing = [(s["index"], s["start"], s["end"]) for s in segments]
    if args.response:
        output = args.response.read_text(encoding="utf-8")
    else:
        reference = (read_word(args.reference) if args.reference.suffix.lower() == ".docx"
                     else args.reference.read_text(encoding="utf-8-sig"))
        output = simple_subtitle_correction("\n".join(s["text"] for s in segments),
                                             reference, os.environ.get("LLM_API_KEY"))
        if not output:
            raise RuntimeError("The model returned no response.")
    _, report = parse_output(output)
    changes = parse_change_report_to_list(report)
    corrected = apply_changes_to_srt(segments, changes)
    if [(s["index"], s["start"], s["end"]) for s in corrected] != original_timing:
        raise ValueError("Subtitle timestamps changed unexpectedly.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Save the explanatory report before the final subtitle artifact.
    write_report(report_path, report)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".srt", delete=False) as file:
        temporary = Path(file.name)
    try:
        write_srt(temporary, corrected)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {len(corrected)} timed entries to {args.output}")


if __name__ == "__main__":
    main()
