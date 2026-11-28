"""An earlier cloud audio chunking alternative."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher


import os


def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global AudioSegment, openai
    from pydub import AudioSegment

    import openai


def historical_entry():
    """Run the old workflow only after explicit opt-in and input/dependency setup."""
    global all_transcript_lines, audio, audio_file, audio_path, chunk, chunk_dir, chunk_length_ms, chunk_path, chunk_paths, f, i, idx, line, lines, result, srt_output_path, start, text, txt_output_path
    _prepare_historical_dependencies()
    # === 设置 OpenAI API Key ===
    openai.api_key = os.environ.get("LLM_API_KEY", "")


    # === 文件路径 ===
    audio_path = 'input/audio.mp3'

    srt_output_path = 'input/input.srt'

    txt_output_path = 'input/reference.txt'

    chunk_dir = 'input/audio_chunks'


    os.makedirs(chunk_dir, exist_ok=True)


    # === 1. 切分音频 ===
    audio = AudioSegment.from_mp3(audio_path)

    chunk_length_ms = 3 * 60 * 1000  # 每段 3 分钟

    chunk_paths = []


    for i, start in enumerate(range(0, len(audio), chunk_length_ms)):
        chunk = audio[start:start + chunk_length_ms]
        chunk_path = os.path.join(chunk_dir, f"chunk_{i}.mp3")
        chunk.export(chunk_path, format="mp3")
        chunk_paths.append(chunk_path)
        print(f"导出音频片段：{chunk_path}")


    # === 2. 调用 Whisper API 转写每段音频 ===
    all_transcript_lines = []

    for i, chunk_path in enumerate(chunk_paths):
        with open(chunk_path, "rb") as audio_file:
            result = openai.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="zh"
            )
        text = result.text.strip()
        print(f"片段 {i} 转写完成，共 {len(text)} 字")
        # 按行保存
        lines = text.splitlines()
        all_transcript_lines.extend(lines)


    # === 3. 保存完整转写文本 ===
    with open(txt_output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_transcript_lines))

    print(f"转写文本已保存：{txt_output_path}")


    # === 4. 生成简单 SRT（占位时间戳） ===
    with open(srt_output_path, "w", encoding="utf-8") as f:
        for idx, line in enumerate(all_transcript_lines, start=1):
            f.write(f"{idx}\n")
            f.write(f"00:00:00,000 --> 00:00:00,000\n")  # 占位时间戳
            f.write(f"{line}\n\n")

    print(f"SRT 文件已生成（占位时间戳）：{srt_output_path}")

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
