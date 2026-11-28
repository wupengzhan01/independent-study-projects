# Reference-guided subtitle correction

Correct terminology in an SRT transcript using a reference article. Technical terms can sound like ordinary words, and a plausible transcription can still be wrong. The program reads the suggested substitutions and applies them inside existing cues, then checks the cue numbers and timestamps.

## Try a saved response

From this folder, run the synthetic example with Python 3.10 or later. It needs only the standard library.

```powershell
python str_updatevdeepseekv3.py examples/input.srt --response examples/response.txt --output output/corrected.srt
python str_updatevdeepseekv3.py --help
```

The example replaces `激光干社` with `激光干涉` and retains both time ranges and the decimal in `2.7`. The program also writes a `.report.txt` file. Pass `--overwrite` to replace existing output.

## Request corrections from a model

```powershell
python -m pip install -r requirements.txt
$env:LLM_API_KEY = "your-own-key"
$env:LLM_BASE_URL = "https://api.deepseek.com"
$env:LLM_MODEL = "deepseek-chat"
python str_updatevdeepseekv3.py input.srt --reference reference.docx --output output/corrected.srt
```

The live command sends the subtitle text and reference to the configured endpoint. A reference can be a Word document or UTF-8 text. Set the environment variables in the shell. See [.env.example](.env.example) for their names.

## Experiments and limits

The [full-rewrite trial](archive/str_update.py) asked for a replacement SRT. Changes to line breaks or timestamps in the reply made it difficult to map the text back to the recording. The [excerpt trial](archive/str_updatev2.py) paired subtitle and reference passages by character count. It needed repeated requests, and corresponding passages could fall into different chunks.

The [edit-table approach](str_updatevdeepseekv3.py) applies original/replacement pairs locally. Its prompt still asks for corrected text as well as the report. Exact matching can replace a repeated phrase in several cues or miss a phrase spanning two cues. The parser skips rows labelled `数字精确化`. The SRT reader joins wrapped lines within a cue.

One experiment stripped punctuation from every cue and accidentally removed decimal dots. The command above preserves punctuation. To compare the stripping rule, pass `normalize=True` to `apply_changes_to_srt`. The [experiment notes](EXPERIMENTS.md) describe the other prompt, alignment and comparison trials.
