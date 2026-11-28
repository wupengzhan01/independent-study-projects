"""First local transcription and simple SRT export."""
import os
import re
import json
import difflib
from difflib import SequenceMatcher



def _prepare_historical_dependencies():
    """Load the dependencies needed by this trial."""
    if os.environ.get("ENABLE_HISTORICAL_EXPERIMENT") != "1":
        raise RuntimeError("Set ENABLE_HISTORICAL_EXPERIMENT=1 before running this trial.")
    global whisper
    import whisper


def historical_entry():
    """Run the old workflow only after explicit opt-in and input/dependency setup."""
    global end, f, h, i, m, model, ms, result, s, segment, start, text
    _prepare_historical_dependencies()
    # 加载模型
    model = whisper.load_model("medium")


    # 转录并生成字幕
    result = model.transcribe('input/audio.mp3', language="zh")


    # 导出为 SRT 格式
    with open("output.srt", "w", encoding="utf-8") as f:
        for i, segment in enumerate(result["segments"], start=1):
            # whisper 会提供每段的开始和结束时间
            start = segment["start"]
            end = segment["end"]
            text = segment["text"].strip()

            # 格式化时间 (hh:mm:ss,ms)
            def format_time(seconds):
                ms = int((seconds - int(seconds)) * 1000)
                h = int(seconds // 3600)
                m = int((seconds % 3600) // 60)
                s = int(seconds % 60)
                return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

            f.write(f"{i}\n{format_time(start)} --> {format_time(end)}\n{text}\n\n")

if __name__ == "__main__":
    print("See ../EXPERIMENTS.md for the functions and inputs used by this trial.")
