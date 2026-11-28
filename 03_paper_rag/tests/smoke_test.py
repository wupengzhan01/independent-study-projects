"""Test PDF extraction, index caching and passage retrieval with synthetic data."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import BatchPDF_RAG_Demo as batch
import rag_pdf_demo as single
from examples.make_example_pdf import create_pdf


class LocalEmbeddings:
    def __init__(self):
        self.calls = 0

    def create(self, model, input):
        self.calls += 1
        texts = [input] if isinstance(input, str) else input
        # These toy vectors test plumbing only.
        data = [SimpleNamespace(embedding=[1.0, 0.0] if "matrix" in text.lower()
                               else [0.0, 1.0]) for text in texts]
        return SimpleNamespace(data=data)


class LocalCompletions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Synthetic answer."))])


def main():
    embeddings = LocalEmbeddings()
    completions = LocalCompletions()
    client = SimpleNamespace(embeddings=embeddings,
                             chat=SimpleNamespace(completions=completions))
    batch.get_client = lambda: client
    single.get_client = lambda: client

    with TemporaryDirectory() as temp:
        root = Path(temp)
        pdf_dir = root / "pdfs"
        pdf_path = create_pdf(pdf_dir / "synthetic_notes.pdf")
        index_dir = root / "indexes"
        text = batch.read_pdf(pdf_path)
        assert "matrix ensemble" in text
        passages = batch.split_text(text, max_tokens=20)
        import tiktoken
        enc = tiktoken.encoding_for_model("gpt-3.5-turbo")
        assert passages and all(len(enc.encode(chunk)) <= 20 for chunk in passages)
        assert "".join(passages) == text
        assert all(len(chunk) <= 30 for chunk in single.split_text(text, chunk_size=30))
        batch.process_pdf_directory(str(pdf_dir), str(index_dir))
        before = embeddings.calls
        batch.process_pdf_directory(str(pdf_dir), str(index_dir))
        assert embeddings.calls == before
        found = batch.retrieve_from_directory("matrix ensemble", str(index_dir), top_k=5)
        assert len(found) == 1 and "matrix ensemble" in found[0]
        index, chunks = batch.load_index(
            str(index_dir / "synthetic_notes.pdf.faiss"),
            str(index_dir / "synthetic_notes.pdf_chunks.npy"),
        )
        assert len(batch.retrieve("matrix ensemble", index, chunks, top_k=5)) == 1
        assert len(single.retrieve("matrix ensemble", index, chunks, top_k=5)) == 1
        batch.process_pdf_directory(str(pdf_dir), str(index_dir), rebuild=True)
        assert embeddings.calls > before
        try:
            batch.build_faiss_index(np.array([], dtype="float32"))
        except ValueError:
            pass
        else:
            raise AssertionError("Empty embeddings should fail clearly.")

        # Exercise both real command-line entry functions without paid requests.
        for module, arguments in (
            (batch, [str(pdf_dir), "--index-dir", str(index_dir),
                     "--query", "matrix ensemble", "--compare-direct"]),
            (single, [str(pdf_path), "--index-dir", str(root / "single_index"),
                      "--query", "matrix ensemble", "--compare-direct"]),
        ):
            output = StringIO()
            start = len(completions.calls)
            with patch.object(sys, "argv", [module.__file__, *arguments]), redirect_stdout(output):
                module.main()
            assert output.getvalue().count("Synthetic answer.") == 2
            requests = completions.calls[start:]
            assert len(requests) == 2
            assert "Synthetic reading note" in requests[0]["messages"][1]["content"]
            assert "Synthetic reading note" not in requests[1]["messages"][1]["content"]
    print("PASS extraction, token/character splitting, index round trip, cache reuse, "
          "forced rebuild, top-k padding and both command-line entry functions. "
          "Embeddings and answers were local test doubles.")


if __name__ == "__main__":
    main()

