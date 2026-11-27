"""Checkpoint tests for phase 5: overlapping chunks."""

from pathlib import Path
from typing import List, Tuple

import pytest
from pydantic import ValidationError

from src.chunking import add_overlap, chunk_file, line_starts
from src.corpus import kind_for_path, list_corpus_files, read_text_file
from src.index_store import DEFAULT_CHUNK_OVERLAP, build_index
from src.models import IndexManifest

TEXT = "aaaa\nbbbb\ncccc\ndddd\n"   # lines start at 0, 5, 10 and 15
SPANS: List[Tuple[int, int]] = [(0, 10), (10, 20)]


def test_no_overlap_keeps_spans() -> None:
    """With overlap 0 (or negative) the spans are returned unchanged."""
    assert add_overlap(TEXT, SPANS, 0, 100) == SPANS
    assert add_overlap(TEXT, SPANS, -5, 100) == SPANS


@pytest.mark.parametrize("overlap, expected", [
    (5, [(0, 10), (5, 20)]),
    (3, [(0, 10), (10, 20)]),
    (100, [(0, 10), (0, 20)]),
])
def test_overlap_moves_starts_back_to_a_line(
        overlap: int, expected: List[Tuple[int, int]]) -> None:
    """A start moves back to the first line start within the overlap."""
    assert add_overlap(TEXT, SPANS, overlap, 100) == expected


@pytest.mark.parametrize("max_size, expected", [
    (12, [(0, 10), (10, 20)]),
    (15, [(0, 10), (5, 20)]),
])
def test_overlap_respects_max_size(
        max_size: int, expected: List[Tuple[int, int]]) -> None:
    """A start never moves so far that the chunk exceeds max_size."""
    assert add_overlap(TEXT, SPANS, 100, max_size) == expected


def test_overlap_on_whole_corpus() -> None:
    """Overlapped chunks keep their ends, fit in 2000 and start on lines."""
    for path in list_corpus_files("data/raw"):
        text = read_text_file(path)
        kind = kind_for_path(path)
        assert text is not None and kind is not None
        plain = chunk_file(path, text, kind, 2000)
        overlapped = chunk_file(path, text, kind, 2000, 400)
        starts = set(line_starts(text))
        assert len(plain) == len(overlapped)
        for before, after in zip(plain, overlapped):
            first = after.first_character_index
            assert after.last_character_index == before.last_character_index
            assert first <= before.first_character_index
            assert before.first_character_index - first <= 400
            assert after.last_character_index - first <= 2000
            assert (first == before.first_character_index
                    or first in starts)
            assert after.text == text[first:after.last_character_index]


def test_manifest_overlap_field() -> None:
    """Old manifests default to no overlap; negative overlaps are invalid."""
    manifest = IndexManifest(index_version="v", max_chunk_size=2000,
                             num_chunks=0, bm25_k1=1.5, bm25_b=0.75)
    assert manifest.chunk_overlap == 0
    with pytest.raises(ValidationError):
        IndexManifest(index_version="v", max_chunk_size=2000,
                      chunk_overlap=-1, num_chunks=0, bm25_k1=1.5,
                      bm25_b=0.75)


def test_build_index_records_overlap(tmp_path: Path) -> None:
    """build_index overlaps by default and records it in the manifest."""
    corpus = tmp_path / "raw"
    corpus.mkdir()
    (corpus / "a.md").write_text("# A\n\n" + "word " * 300 + "\n\n# B\n\n"
                                 + "text " * 300 + "\n", encoding="utf-8")
    default = build_index(str(corpus), 2000)
    assert default.manifest.chunk_overlap == DEFAULT_CHUNK_OVERLAP == 400
    plain = build_index(str(corpus), 2000, chunk_overlap=0)
    assert plain.manifest.chunk_overlap == 0
    assert (default.chunks[1].first_character_index
            < plain.chunks[1].first_character_index)