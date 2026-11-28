"""Generate timed bilingual subtitles using punctuation, spaces or a reference transcript."""
import os
import re
import difflib
from difflib import SequenceMatcher
current_idx = 0
PUNCTS = "。！？；，.!?;,——–"

def clean_text(text: str) -> str:
    """
    去除文本中的标点符号和空格（含中英文空格），
    保留数字内部的逗号和小数点。
    """
    # 用占位符保护数字内部的 , 和 .
    text = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', text)

    # 去除其他标点
    text = re.sub(rf"[{PUNCTS}]", "", text)

    # 去空格（中英文空格）
    text = re.sub(r"[\s\u3000]", "", text)

    # 还原数字内部的 , 和 .
    text = text.replace("<NUMSEP>", ".")

    return text

def split_text_preserve_numbers(text: str):
    """
    按标点分句（不保留标点），同时保留数字内部的逗号和小数点不切分。
    
    返回：list，每个元素为一段文本
    """
    # 用占位符保护数字内部的 , 和 .
    text_protected = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', text)

    # 按标点切分（不保留标点）
    segments = re.split(rf'[{PUNCTS}]', text_protected)

    # 去空和还原数字占位符
    result = [seg.replace("<NUMSEP>", ".").strip() for seg in segments if seg.strip()]

    return result

def split_text_preserve_numbersv2(text: str):
    """
    按标点和空格分句（不保留分隔符），
    同时保留数字内部的逗号和小数点不切分。
    
    返回：list，每个元素为一段文本
    """
    # 用占位符保护数字内部的 , 和 .
    text_protected = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', text)

    # 按标点或空格切分（不保留分隔符）
    segments = re.split(rf'[{PUNCTS}\s]+', text_protected)

    # 去空和还原数字占位符
    result = [seg.replace("<NUMSEP>", ".").strip() for seg in segments if seg.strip()]

    return result

def split_text_end_indices_pure(template_text: str):
    """
    按标点分句（保留数字内部的 , 和 .），
    返回每个片段在纯文本（去标点、空格后的文本）中的结束索引。
    """
    # 保护数字内部的 , 和 .
    text_protected = re.sub(r'(\d)[,.](\d)', r'\1<NUMSEP>\2', template_text)

    end_indices = []
    start = 0
    pure_len = 0  # 累积纯文本长度

    for i, ch in enumerate(text_protected):
        if ch in PUNCTS:
            if i > start:
                seg = text_protected[start:i]
                # 去掉标点和空格
                seg_clean = re.sub(rf"[{PUNCTS}\s]", "", seg).replace("<NUMSEP>", ".")
                if seg_clean:
                    pure_len += len(seg_clean)
                    end_indices.append(pure_len)
            start = i + 1
    # 添加最后一段
    if start < len(text_protected):
        seg = text_protected[start:]
        seg_clean = re.sub(rf"[{PUNCTS}\s]", "", seg).replace("<NUMSEP>", ".")
        if seg_clean:
            pure_len += len(seg_clean)
            end_indices.append(pure_len)

    return end_indices

def is_contained_or_similar(pure_text, pure_cand, threshold=0.5):
    """
    判断 pure_text 是否“包含”在 pure_cand 中（允许错字），或者相似度超过阈值。
    
    返回：
        bool: 是否匹配成功
    """
    len_text = len(pure_text)
    best_ratio = 0
    
    # 滑动窗口遍历 pure_cand
    for i in range(len(pure_cand) - len_text + 1):
        window = pure_cand[i:i+len_text]
        ratio = SequenceMatcher(None, pure_text, window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
        if best_ratio >= 0.95:  # 足够高直接返回 True
            return True
    
    # 最终根据 threshold 判断
    return best_ratio >= threshold

def best_match_idx(text, nlp_texts, threshold=0.5):
    """
    在 nlp_texts[current_idx] 和 nlp_texts[current_idx+1] 中寻找与 text 最匹配的句子。
    支持纯文字包含判定，匹配成功返回 idx，否则 None
    """
    global current_idx
    candidates = []
    for i in [current_idx, current_idx + 1]:
        if i < len(nlp_texts):
            candidates.append((i, nlp_texts[i]["text"]))

    scores = []
    for i, cand_text in candidates:
        # 去掉标点，只匹配纯文字部分
        pure_text =clean_text(text)      #re.sub(r'[。！？；，.!?;,]', '', text)
        pure_cand =clean_text(cand_text) #re.sub(r'[。！？；，.!?;,]', '', cand_text)

        if is_contained_or_similar(pure_text, pure_cand, threshold=threshold):
            ratio = 1.0
        else:
            # 如果不“部分包含”，再计算整体相似度
            ratio = SequenceMatcher(None, pure_text, pure_cand).ratio()

        scores.append((i, ratio))

    if not scores:
        return None
    best_idx, best_score = max(scores, key=lambda x: x[1])
    if best_score >= threshold:
        return best_idx
    return None

def match_text_with_template(pure_text, pure_template, threshold=0.5):
    best_ratio = 0
    best_index = 0
    len_text = len(pure_text)
    
    # 滑动窗口
    for i in range(len(pure_template) - len_text + 1):
        window = pure_template[i:i+len_text]
        ratio = SequenceMatcher(None, pure_text, window).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_index = i
        if best_ratio >= 0.95:  # 足够高就提前返回
            break
    
    if best_ratio >= threshold:
        return True, best_index, len_text
    else:
        return False, None, 0

def split_text_by_match_using_end_indices(pure_text_clean, end_indices, start_idx, match_len):
    result = []
    current_pos = 0
    end_match = start_idx + match_len

    for seg_end in end_indices:
        seg_start = seg_end - (seg_end - current_pos)  # 可简化为 current_pos
        if seg_end <= start_idx:
            current_pos = seg_end
            continue
        elif seg_start >= end_match:
            break
        else:
            overlap_start = max(seg_start, start_idx)
            overlap_end = min(seg_end, end_match)
            part_len = overlap_end - overlap_start
            part = pure_text_clean[current_pos: current_pos + part_len]
            if part.strip():
                result.append(part.strip())
            current_pos += part_len

    if current_pos < match_len:
        result.append(pure_text_clean[current_pos:match_len].strip())
    if not result:
        result = [pure_text_clean.strip()]
    return result

def split_sentences_by_template(text, template_text, threshold=0.7):
    """按模板标点对 text 进行切分"""
    pure_text = clean_text(text)
    pure_template = clean_text(template_text)

    # ✅ 优先判断包含情况
    # if pure_text in pure_template :
    if is_contained_or_similar(pure_text, pure_template, threshold=0.5):
        match_ok = True
    else:
        # 再判断相似度
        ratio = difflib.SequenceMatcher(None, pure_text, pure_template).ratio()
        match_ok = ratio >= threshold

    if not match_ok:
        return [text.strip()]

    # 提取模板分块（按标点）
    # segments = re.split(rf"[{PUNCTS}]", template_text)
    # segments = [seg.strip() for seg in segments if seg.strip()]
    segments=split_text_preserve_numbers(template_text)
    end_indices = split_text_end_indices_pure(template_text)
    match_ok,indx0,seglen=match_text_with_template(pure_text,pure_template)
    if not match_ok:
        return [text.strip()]
    result=split_text_by_match_using_end_indices(pure_text, end_indices, indx0, seglen)


    return [r for r in result if r]

def process_text(text, nlp_texts):
    """主流程：匹配 + 切分"""
    global current_idx
    best_idx = best_match_idx(text, nlp_texts)
    if best_idx is None:
        return [text.strip()]  # 未匹配
    current_idx = best_idx
    template_text = nlp_texts[current_idx]["text"]
    return split_sentences_by_template(text, template_text)

def split_sentences(text):
    """
    按中英文标点断句，包括：
    中文：。！？；，
    英文：.!?;,
    """
    sentences = re.split(r'([。！？；，.!?;,])', text)
    result = []
    temp = ""
    for s in sentences:
        if s.strip() == "":
            continue
        temp += s
        if s in "。！？；，.!?;,":
            result.append(temp)
            temp = ""
    if temp:
        result.append(temp)
    return result

def getnlptext(word_file, speakers=None):
    """Read reference dialogue from DOCX or UTF-8 text.

    Optional speaker names select matching Speaker: paragraphs. With no names,
    every nonempty paragraph is available to the template matcher.
    """
    from pathlib import Path
    path = Path(word_file)
    if path.suffix.lower() == ".docx":
        from docx import Document
        paragraphs = [p.text for p in Document(path).paragraphs]
    else:
        paragraphs = path.read_text(encoding="utf-8-sig").splitlines()
    rows = []
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        match = re.match(r"^([^:：]+)[:：](.*)$", paragraph)
        if speakers:
            if not match or match.group(1).strip() not in speakers:
                continue
        speaker, text = (match.groups() if match else ("", paragraph))
        if text.strip():
            rows.append({"speaker": speaker.strip(), "text": text.strip()})
    if not rows:
        raise ValueError("The reference contains no matching text.")
    return rows


def format_time(seconds: float) -> str:
    """秒数转成 SRT 时间格式"""
    ms = int((seconds - int(seconds)) * 1000)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(result, output_path, mode="spaces", reference=None):
    """Apply the character-count timing heuristic to Whisper segments."""
    global current_idx
    current_idx = 0
    if mode == "template" and not reference:
        raise ValueError("Template splitting needs reference text.")
    splitters = {
        "punctuation": split_text_preserve_numbers,
        "spaces": split_text_preserve_numbersv2,
    }
    cues = []
    for segment in result["segments"]:
        words = segment.get("words", [])
        text = segment["text"].strip()
        sentences = (process_text(text, reference) if mode == "template"
                     else splitters[mode](text))
        word_idx = 0
        for sent in sentences:
            start = end = None
            char_count = 0
            while word_idx < len(words) and char_count < len(sent):
                word = words[word_idx]
                start = word["start"] if start is None else start
                end = word["end"]
                char_count += len(word["word"])
                word_idx += 1
            if start is not None and end is not None:
                cues.append((start, end, sent))
    from pathlib import Path
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use an atomic replace so an interrupted write does not become a cache hit.
    import tempfile
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        for index, (start, end, text) in enumerate(cues, 1):
            file.write(f"{index}\n{format_time(start)} --> {format_time(end)}\n{text}\n\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(cues)


def transcribe_mp3(mp3_path, model, output_path, mode="spaces", reference=None):
    """Run the local Whisper model, then apply the selected split rule."""
    result = model.transcribe(str(mp3_path), language="Chinese",
                              initial_prompt="以下是普通话句子",
                              word_timestamps=True)
    return segments_to_srt(result, output_path, mode, reference)


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Generate local podcast subtitles")
    parser.add_argument("input", type=Path, help="MP3 file, folder, or saved Whisper JSON")
    parser.add_argument("--mode", choices=("punctuation", "spaces", "template"), default="spaces")
    parser.add_argument("--reference", type=Path, help="DOCX or UTF-8 text for template splitting")
    parser.add_argument("--speakers", nargs="+", help="Optional names in Speaker: paragraphs")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--whisper-model", default="medium", help="Model name or local .pt file")
    parser.add_argument("--download-root", help="Whisper model cache")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not args.input.exists():
        parser.error("Input does not exist.")
    if args.mode == "template" and not args.reference:
        parser.error("--reference is required for template mode.")
    reference = getnlptext(args.reference, args.speakers) if args.reference else None
    files = sorted(args.input.rglob("*.mp3")) if args.input.is_dir() else [args.input]
    if not files:
        parser.error("No MP3 files found.")
    model = None
    for path in files:
        relative = path.relative_to(args.input) if args.input.is_dir() else Path(path.name)
        output = args.output_dir / relative.parent / (path.stem + "_" + args.mode + ".srt")
        if output.exists() and not args.overwrite:
            print(f"Already processed: {output}")
            continue
        if path.suffix.lower() == ".json":
            result = json.loads(path.read_text(encoding="utf-8"))
            count = segments_to_srt(result, output, args.mode, reference)
        elif path.suffix.lower() == ".mp3":
            if model is None:
                import whisper
                model = whisper.load_model(args.whisper_model, download_root=args.download_root)
            count = transcribe_mp3(path, model, output, args.mode, reference)
        else:
            parser.error("Use an MP3 file, a folder, or Whisper JSON.")
        print(f"Wrote {count} cues to {output}")


if __name__ == "__main__":
    main()
