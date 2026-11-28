# Question answering over research papers

Given a question and a folder of PDFs, this prototype finds relevant passages and sends them to a language model. It uses the same pretrained embedding model for the documents and the question. FAISS stores and searches the vectors locally.

`rag_pdf_demo.py` searches one PDF in windows of 500 characters. `BatchPDF_RAG_Demo.py` uses windows of up to 500 tokens, keeps an index per PDF and ranks matches across papers. Both read extractable PDF text. Scanned pages require OCR before indexing. The [retrieval experiments](EXPERIMENTS.md) cover batching, caching, prompts and distance thresholds.

## Run

Use Python 3.10 or newer. From this folder, install the dependencies and create a small synthetic PDF.

```shell
python -m pip install -r requirements.txt
python examples/make_example_pdf.py
```

Set `OPENAI_API_KEY` in your shell before calling a model. Optional variables are `OPENAI_BASE_URL`, `OPENAI_EMBEDDING_MODEL` and `OPENAI_CHAT_MODEL`. The defaults are `text-embedding-3-large` and `gpt-3.5-turbo`. Choose model names supported by your account. Indexing sends passages to the embedding API. Answering sends the question and selected text to the chat API.

```shell
python BatchPDF_RAG_Demo.py examples/pdfs --index-dir index_dir --query "What is a matrix ensemble?" --top-k 5 --compare-direct
python rag_pdf_demo.py examples/pdfs/synthetic_notes.pdf --index-dir single_pdf_index --query "What is a matrix ensemble?"
```

Replace `examples/pdfs` with your paper directory. The presentation example used four papers and produced 251 passages. The small example above uses synthetic reading notes. With `--compare-direct`, the program also asks the same question without supplying passages.

The batch script reuses an index by filename. Use `--rebuild` after changing a paper or the embedding model. Run one indexing process per cache directory. For the single-PDF script, use a separate cache directory for each paper.

## Check retrieval locally

```shell
python tests/smoke_test.py
python tests/check_history.py
```

The smoke test uses toy vectors and synthetic answers to check splitting, index reuse and retrieval. The tokenizer may download its vocabulary the first time it runs.
