# Bilingual subtitle experiments

The September 2025 experiments compare cue boundaries from word timing, punctuation, whitespace and a written transcript.

## Transcription and cue boundaries

- [First local transcription and simple SRT export](experiments/01_first_local_transcription.py). Export each Whisper segment with its start and end times as one SRT cue.
- [Word timestamps and punctuation splitting](experiments/02_word_timestamp_experiment.py). Split a segment at punctuation and estimate cue boundaries from word timestamps and character counts. Decimal points can be mistaken for sentence boundaries.
- [Recursive folder scan and skip-existing outputs](experiments/03_recursive_batch_transcription.py). Walk an MP3 directory recursively, transcribe each recording and skip files that already have an SRT.
- [Reference paragraph matching and punctuation transfer](experiments/04_reference_candidate_matching.py). Match speech against the current and next paragraphs of a Word transcript, then use the selected paragraph to place cue breaks. A missing candidate can interrupt matching.
- [Protect separators inside numbers before matching](experiments/05_decimal_protection.py). Mask commas and dots between digits during matching. Restoring both as dots keeps 2.7 together but changes 1,234 to 1.234.
- [Contained text versus fuzzy-match candidates](experiments/06_substring_similarity.py). Combine substring containment and fuzzy similarity to rank candidate reference paragraphs.
- [Sliding-window matching within a longer template](experiments/07_sliding_window_template_match.py). Slide a window over a longer reference paragraph and stop when a match exceeds the threshold. A short reference can leave a longer transcription unmatched.
- [Map reference punctuation to normalized end indices](experiments/08_template_end_indices.py). Map punctuation in the normalized reference to character offsets in the transcribed text.
- [Revise interval-boundary selection](experiments/09_end_index_boundary_revision.py). Compare different start and end offsets at the edge of a matched interval.
- [Compare punctuation, spaces and reference-guided alternatives](experiments/10_space_and_number_split_trial.py). Compare punctuation, whitespace and reference-based cue boundaries on the same transcription. Cutting at spaces can split an English phrase.
- [An earlier cloud audio chunking alternative](experiments/11_cloud_audio_chunk_trial.py). Slice audio into chunks, send them to a hosted transcription service and concatenate the text. The SRT branch uses zero timestamps.

## Podcast dialogue and audio preparation

These experiments use a text-to-speech workflow to prepare podcast audio from written dialogue.

- [Initial DOCX dialogue intake](experiments/12_docx_dialogue_intake.py). Parse speaker-labelled Word paragraphs into a list of speaker and text pairs. Lines without a full-width colon or a known speaker are skipped.
- [Mapped dialogue and timed audio-preparation request](experiments/13_mapped_dialogue_audio_pipeline.py). Build an inverse speaker map, flag unrecognized paragraphs and submit structured dialogue to a speech-generation SDK. The program measures elapsed time.
- [Structured, plain-text and prompt-based audio inputs](experiments/14_structured_text_prompt_inputs.py). Try structured dialogue, plain text and a prompt for limited dialogue expansion. The caller omits the two required arguments to getnlptext(), so this version stops before sending a request.

## Running a trial

Use the commands in the [project README](README.md) for the end-to-end workflow. Several files contain individual functions that need the helpers from neighboring experiments. For a trial that defines `historical_entry()`, configure the input paths and optional libraries in `requirements-historical.txt`, set `ENABLE_HISTORICAL_EXPERIMENT=1` and call the function explicitly.
