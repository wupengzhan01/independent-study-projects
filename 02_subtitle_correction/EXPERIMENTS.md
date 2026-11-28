# Subtitle correction experiments

The September 2025 experiments test how much context the model needs to correct terminology and how to keep subtitle timing intact.

## Rewriting and alignment

- [Full SRT and reference in one prompt](experiments/01_full_srt_rewrite.py). Ask a model to rewrite the full SRT using a reference and return both subtitles and an edit report. A long reply can end early or change timecodes.
- [Rewrite text separately and map lines back to cues](experiments/02_text_only_sequential_mapping.py). Request text only, then assign the returned lines to the timed cues in order. An omitted line shifts the following assignments.
- [An unfinished cue-mapping edit](experiments/03_unfinished_mapping_edit.py.txt). An unfinished edit to the cue-mapping loop has an indentation error.
- [Pair subtitle chunks with a larger reference excerpt](experiments/04_paired_excerpt_calls.py). Pair 800-character subtitle groups with successive reference excerpts for repeated calls. Related passages can fall in different chunks.
- [Revise the reference excerpt allocation](experiments/05_reference_chunk_size_revision.py). Reduce the reference grouping size from 1,500 to 300 characters while keeping the allocation factor at two.
- [Clean chunk output and compare reconstructed text](experiments/06_chunk_cleaning_and_diff.py). Strip response headings, reconstruct the subtitles and inspect changes using difflib. Formatting changes also appear in the comparison.
- [Return to full context with stricter term and semantic rules](experiments/07_full_context_prompt_constraints.py). Send the full context with tighter instructions about terminology, meaning and scope. The available context still limits the transcript length.
- [Try a direct HTTP completion request](experiments/08_direct_http_completion.py). Call the completion endpoint over HTTP with explicit temperature and output settings, then parse the JSON response.
- [Anchor-based matching and a separate rewrite pass](experiments/09_anchor_alignment_and_second_pass.py). Match the first and last characters of each cue, then ask for a second pass on timing. Changing either anchor can prevent a match.

## Edit reports and replacements

- [Parse term replacements and apply them in Python](experiments/10_change_table_replacement.py). Parse an edit table and replace exact phrases inside existing cues. A phrase that crosses a cue boundary can be missed.
- [Constrain model edits to local corrections](experiments/11_local_edit_prompt_refinement.py). Restrict the prompt to local wording and terminology corrections. It still asks for the corrected text and the change report.
- [Filter numeric-precision suggestions](experiments/12_numeric_precision_filter.py). Skip report rows marked 数字精确化. Filtering depends on the exact wording returned by the model.
- [Batch correction with local before/after comparisons](experiments/13_batch_and_local_diff.py). Run correction in batches and compare the original and corrected text with SequenceMatcher.
- [A formatting cleanup with an unwanted side effect](experiments/14_global_punctuation_removal.py). Strip punctuation and spaces after replacing terms. This also removes decimal points and spaces from untouched cues.
- [Try model-generated comparison reports around batch correction](experiments/15_model_diff_report_and_batch.py). Ask the model to describe differences between the original and revised text, then compare the result with a local text diff. The extra request consumes tokens.

## Running a trial

Use the commands in the [project README](README.md) for the end-to-end workflow. Several files contain individual functions that need the helpers from neighboring experiments. For a trial that defines `historical_entry()`, configure the input paths and optional libraries in `requirements-historical.txt`, set `ENABLE_HISTORICAL_EXPERIMENT=1` and call the function explicitly.
