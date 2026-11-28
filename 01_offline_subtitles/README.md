# Offline bilingual podcast subtitles

This project generates SRT subtitles for a Mandarin podcast that uses English terms and numbers. It compares three ways to divide the same transcription into cues.

| Mode | How it chooses a cue boundary |
| --- | --- |
| `punctuation` | Split at punctuation and protect separators between digits. |
| `spaces` | Also split at whitespace. This can reveal a pause or break an English phrase. |
| `template` | Match each passage against the written transcript and use its punctuation. |

Whisper supplies the word timings. A character-count heuristic groups those words into subtitle cues. This estimates timing and can place a boundary inside a phrase. Both number-aware rules turn a comma between digits into a dot, so `1,234` becomes `1.234`.

## Compare the rules offline

Run these commands from this folder with Python 3.10 or later. The example uses synthetic word timings and needs only the standard library.

```powershell
python whisperdemov2.py examples/whisper_result.json --mode punctuation --output-dir output/punctuation
python whisperdemov2.py examples/whisper_result.json --mode spaces --output-dir output/spaces
python whisperdemov2.py examples/whisper_result.json --mode template --reference examples/reference.txt --output-dir output/template
```

The three runs produce two, three and two cues. All keep `2.7` together. The whitespace rule splits `tipping point` into separate cues.

## Transcribe audio

Install FFmpeg and the Python dependencies. Whisper may download a model on first use. For offline transcription, cache the model first or supply the path to a local model.

```powershell
python -m pip install -r requirements.txt
python whisperdemov2.py input_audio --mode spaces --output-dir output
python whisperdemov2.py episode.mp3 --mode template --reference transcript.docx --output-dir output
python whisperdemov2.py --help
```

A folder input triggers a recursive MP3 scan. Existing subtitle files are skipped unless you pass `--overwrite`. The transcription uses a Mandarin language hint. In template mode, `--speakers` selects reference paragraphs by speaker.

The [subtitle and podcast experiments](EXPERIMENTS.md) cover batch scanning, decimal protection, matching against a reference and ways to prepare speaker-labelled dialogue. The [punctuation splitter](archive/whisperdemo_splitter.py) shows the earlier rule.
