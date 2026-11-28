# Project experiments

| Project | Starting point | What I tried next |
| --- | --- | --- |
| [Bilingual subtitles](01_offline_subtitles/EXPERIMENTS.md) | Punctuation could split a decimal or leave spoken Chinese and English in awkward groups. | Compared boundaries based on punctuation, spaces and a written transcript. Used word timings to place the subtitle cues. |
| [Subtitle correction](02_subtitle_correction/EXPERIMENTS.md) | A technical term could sound like an everyday word. Rewriting a whole transcript could also change its timings. | Compared whole-transcript and excerpt prompts, then requested a list of replacements that a program could apply to the subtitle text. |
| [Paper retrieval](03_paper_rag/EXPERIMENTS.md) | A specialist question could need a short passage from any one of several long papers. | Tried batching embeddings, caching an index per PDF, varying the retrieval threshold and changing from character to token windows. |
| [Scan routes](04_scan_route_planning/EXPERIMENTS.md) | A nearby stop could send the route back through an area already scanned. | Counted unseen cells around candidate stops and compared grid sampling, heading limits and local route refinements. The [early trials](04_scan_route_planning/early_route_trials/) include a graph-ordering attempt that failed on trees with odd-degree endpoints. |
| [Cursor trajectories](05_cursor_trajectories/EXPERIMENTS.md) | Two movements can trace similar shapes at very different speeds. | Varied the [sampling rules](05_cursor_trajectories/acquisition/), tried wind-based and neural generators, and compared speed, direction, step length and timing against recorded drags. |
