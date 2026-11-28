# PDF retrieval experiments

The September 2025 trials began with one question and one PDF. Applying the same idea to a folder of papers meant working out how to avoid embedding every passage again, and how to decide which papers should contribute context to an answer.

| Trial | Approach and observation |
| --- | --- |
| [One request per passage](experiments/01_single_per_chunk_retrieval.py) | Split extracted text every 500 characters, embed each passage and retrieve its nearest neighbors in a FAISS index. Long papers required many requests. |
| [Batched embeddings](experiments/02_batched_embedding_requests.py) | Submitted 30 passages per request and collected the vectors in input order. |
| [Cached single-PDF index](experiments/03_single_cached_rag.py) | Reused the index and text arrays when both existed. The answer prompt supplied the retrieved passages alongside the question. Changing the underlying PDF requires rebuilding the cache. |
| [Direct-answer comparison](experiments/04_rag_direct_comparison.py.txt) | Asked the model with and without passages. The prompt wording also changed, which limits what can be attributed to retrieval. This fragment depends on the surrounding single-PDF program. |
| [Searching across papers](experiments/05_batch_character_global_search.py) | Indexed each paper separately and pooled candidate passages across indexes. In this version the distance check only controlled the log message. |
| [Optional context](experiments/06_optional_context_prompt.py) | Used one answer function for both conditions. When passages were available, the function included them in the question prompt. |
| [Token windows](experiments/07_token_window_splitter.py) | Replaced fixed character counts with 500-token windows. A boundary can still fall inside a sentence, a multi-byte character or a passage needed to interpret the next one. |

## Which papers enter the candidate list?

`IndexFlatL2` returns squared L2 distances. Early trials moved the distance check into and out of the candidate-selection loop and tried cutoffs of 1, 1.1, 1.2 and 1.5, along with a permissive value of one million. The batch program admits a paper when its nearest passage is closer than 1.5, pools candidates from qualifying papers and returns the top matches. The cutoff depends on the embedding model and corpus. [Threshold and prompt revisions](experiments/08_recorded_edits.diff)

When an index has fewer items than requested, FAISS can return a padding index of `-1`. The early trials could then repeat the last passage. The single- and multi-PDF commands in the project root skip invalid indices.

## Running earlier trials

To enable model requests in the three standalone experiments, set `RAG_RUN_HISTORICAL_EXPERIMENTS=1` and `OPENAI_API_KEY`. Supply a PDF with `RAG_EXPERIMENT_PDF` or a directory with `RAG_EXPERIMENT_PDF_DIR`. The programs write indexes in the working directory.
