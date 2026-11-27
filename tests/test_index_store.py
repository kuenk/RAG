"""Checkpoint tests for phase 3: building, saving and loading the index."""

import json
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.bm25 import DEFAULT_B, DEFAULT_K1
from src.index_store import (
    CHUNKS_FILE,
    MANIFEST_FILE,
    MATRIX_FILE,
    VOCABULARY_FILE,
    build_index,
    load_index,
    save_index,
)
from src.tokenizer import tokenize


@pytest.fixture
def small_corpus(tmp_path: Path) -> str:
    """A tiny corpus with one Python file, one Markdown file and a JSON."""
    corpus = tmp_path / "raw"
    (corpus / "pkg").mkdir(parents=True)
    (corpus / "docs").mkdir()
    (corpus / "pkg" / "a.py").write_text(
        "def load_adapter():\n    return 1\n", encoding="utf-8")
    (corpus / "docs" / "b.md").write_text(
        "# LoRA\n\nLoad adapters at runtime.\n", encoding="utf-8")
    (corpus / "data.json").write_text("{}", encoding="utf-8")
    return str(corpus)


def test_build_index(small_corpus: str) -> None:
    """Indexable files are chunked, tokenized and described by a manifest."""
    index = build_index(small_corpus, 2000)
    assert [chunk.file_path for chunk in index.chunks] == [
        small_corpus + "/docs/b.md", small_corpus + "/pkg/a.py"]
    assert index.bm25.num_documents == 2
    assert index.manifest.num_chunks == 2
    assert index.manifest.max_chunk_size == 2000
    assert index.manifest.bm25_k1 == DEFAULT_K1
    assert index.manifest.bm25_b == DEFAULT_B
    assert len(index.manifest.index_version) == 36


def test_every_build_gets_a_new_version(small_corpus: str) -> None:
    """Two builds of the same corpus have different index versions."""
    first = build_index(small_corpus, 2000)
    second = build_index(small_corpus, 2000)
    assert first.manifest.index_version != second.manifest.index_version


def test_save_and_load_round_trip(small_corpus: str, tmp_path: Path) -> None:
    """A loaded index is equal to the saved one and ranks the same."""
    index = build_index(small_corpus, 2000)
    index_dir = tmp_path / "nested" / "processed"
    save_index(index, str(index_dir))
    for name in (MANIFEST_FILE, CHUNKS_FILE, VOCABULARY_FILE, MATRIX_FILE):
        assert (index_dir / name).is_file()
    loaded = load_index(str(index_dir))
    assert loaded.manifest == index.manifest
    assert loaded.chunks == index.chunks
    assert loaded.bm25.vocabulary == index.bm25.vocabulary
    query = tokenize("How to load an adapter?")
    assert loaded.bm25.top_k(query, 5) == index.bm25.top_k(query, 5)
    assert loaded.bm25.top_k(query, 5) != []


def test_load_missing_directory(tmp_path: Path) -> None:
    """Loading from a directory without an index raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_index(str(tmp_path / "does_not_exist"))


def test_load_missing_file(small_corpus: str, tmp_path: Path) -> None:
    """A missing index file raises FileNotFoundError."""
    save_index(build_index(small_corpus, 2000), str(tmp_path / "idx"))
    (tmp_path / "idx" / VOCABULARY_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        load_index(str(tmp_path / "idx"))


def test_load_inconsistent_files(small_corpus: str, tmp_path: Path) -> None:
    """A manifest that disagrees with the other files raises ValueError."""
    save_index(build_index(small_corpus, 2000), str(tmp_path / "idx"))
    manifest_path = tmp_path / "idx" / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["num_chunks"] = 99
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        load_index(str(tmp_path / "idx"))


def test_load_corrupted_manifest(small_corpus: str, tmp_path: Path) -> None:
    """A manifest that is not valid JSON raises ValidationError."""
    save_index(build_index(small_corpus, 2000), str(tmp_path / "idx"))
    (tmp_path / "idx" / MANIFEST_FILE).write_text("{ broken",
                                                  encoding="utf-8")
    with pytest.raises(ValidationError):
        load_index(str(tmp_path / "idx"))


def test_whole_corpus_round_trip(tmp_path: Path) -> None:
    """The real corpus builds within the time limit and reloads intact."""
    start = time.perf_counter()
    index = build_index("data/raw", 2000)
    assert time.perf_counter() - start < 300
    save_index(index, str(tmp_path / "processed"))
    loaded = load_index(str(tmp_path / "processed"))
    assert loaded.manifest.num_chunks == len(index.chunks)
    query = tokenize("How do I load a LoRA adapter at runtime?")
    assert loaded.bm25.top_k(query, 10) == index.bm25.top_k(query, 10)