"""Check experiment files and test API opt-in without making network requests."""

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import patch


def main():
    root = Path(__file__).resolve().parent.parent
    directory = root / "experiments"
    sys.path.insert(0, str(directory))
    manifest = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    for item in manifest["artifacts"]:
        path = root / item["file"]
        source = path.read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(source).hexdigest() == item["sha256"], path.name

    modules = []
    with patch.dict(os.environ, {"RAG_RUN_HISTORICAL_EXPERIMENTS": ""}), patch.object(
        socket.socket, "connect", side_effect=AssertionError("Network use during experiment import")
    ):
        for path in sorted(directory.glob("*.py")):
            ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
            spec = importlib.util.spec_from_file_location("experiment_" + path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
        for path in directory.glob("*.py.txt"):
            ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        import _historical_runtime
        try:
            _historical_runtime.get_client()
        except SystemExit as error:
            assert "RAG_RUN_HISTORICAL_EXPERIMENTS=1" in str(error)
        else:
            raise AssertionError("Historical API use must require opt-in")

    environment = os.environ.copy()
    environment.pop("RAG_RUN_HISTORICAL_EXPERIMENTS", None)
    environment.pop("OPENAI_API_KEY", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in (
        "01_single_per_chunk_retrieval.py",
        "03_single_cached_rag.py",
        "05_batch_character_global_search.py",
    ):
        result = subprocess.run(
            [sys.executable, str(directory / name)], env=environment,
            capture_output=True, text=True,
        )
        assert result.returncode != 0
        assert "RAG_RUN_HISTORICAL_EXPERIMENTS=1" in result.stderr, result.stderr
        assert "Traceback" not in result.stderr, result.stderr
    print(f"PASS {len(modules)} module imports, example syntax, file checksums "
          "and three API opt-in checks.")


if __name__ == "__main__":
    main()
