"""Checkpoint tests for phase 3: the BM25 index."""

import math
import time
from typing import List, Tuple

import pytest

from src.bm25 import DEFAULT_B, DEFAULT_K1, BM25Index
from src.chunking import chunk_file
from src.corpus import kind_for_path, list_corpus_files, read_text_file
from src.models import AnsweredQuestion, Chunk, RagDataset
from src.tokenizer import document_tokens, tokenize

DOCUMENTS = [
    ["lora", "adapter", "load"],
    ["lora", "lora", "model"],
    ["cache", "model", "model", "model"],
    [],
]


def test_build_vocabulary_and_counts() -> None:
    """Tokens get ids in order of first appearance; counts are kept."""
    index = BM25Index.build(DOCUMENTS)
    assert index.vocabulary == {"lora": 0, "adapter": 1, "load": 2,
                                "model": 3, "cache": 4}
    assert index.term_frequencies.shape == (4, 5)
    assert index.term_frequencies[1, 0] == 2
    assert index.term_frequencies[2, 3] == 3
    assert index.term_frequencies[0, 4] == 0


def test_document_lengths() -> None:
    """Lengths count tokens, repetitions included; empty documents count."""
    index = BM25Index.build(DOCUMENTS)
    assert list(index.document_lengths) == [3, 3, 4, 0]
    assert index.average_length == pytest.approx(2.5)
    assert index.num_documents == 4


def test_idf_favours_rare_tokens() -> None:
    """A token in fewer documents weighs more; every weight is positive."""
    index = BM25Index.build(DOCUMENTS)
    adapter = index.idf[index.vocabulary["adapter"]]
    lora = index.idf[index.vocabulary["lora"]]
    assert adapter > lora > 0


def test_score_matches_formula() -> None:
    """The score of one document equals the BM25 formula by hand."""
    index = BM25Index.build([["a", "b"], ["b"]])
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = DEFAULT_K1 * (1 - DEFAULT_B + DEFAULT_B * 2 / 1.5)
    expected = idf * 1 * (DEFAULT_K1 + 1) / (1 + norm)
    scores = index.score(["a"])
    assert scores[0] == pytest.approx(expected)
    assert scores[1] == 0


def test_score_only_matching_documents() -> None:
    """Only documents containing a query token get a positive score."""
    index = BM25Index.build(DOCUMENTS)
    assert list(index.score(["adapter"]) > 0) == [True, False, False, False]


def test_score_unknown_and_empty_queries() -> None:
    """Unknown tokens and empty queries give all-zero scores."""
    index = BM25Index.build(DOCUMENTS)
    assert not index.score(["unknown"]).any()
    assert not index.score([]).any()


def test_term_frequency_saturates() -> None:
    """Repeating a token raises the score, but less than proportionally."""
    index = BM25Index.build([["a", "x"], ["a", "a"]])
    once, twice = index.score(["a"])
    assert once < twice < 2 * once


def test_long_documents_are_penalised() -> None:
    """With the same count, a shorter document scores higher."""
    index = BM25Index.build([["a"], ["a", "x", "y", "z"]])
    short, long = index.score(["a"])
    assert short > long > 0


def test_top_k_order_and_filtering() -> None:
    """Results are sorted by score and zero scores are left out."""
    index = BM25Index.build(DOCUMENTS)
    results = index.top_k(["model"], 10)
    assert [document for document, _ in results] == [2, 1]
    assert results[0][1] > results[1][1] > 0
    assert [document for document, _ in index.top_k(["model"], 1)] == [2]


def test_top_k_degenerate_inputs() -> None:
    """k <= 0, unknown or empty queries give no results."""
    index = BM25Index.build(DOCUMENTS)
    assert index.top_k(["model"], 0) == []
    assert index.top_k(["model"], -3) == []
    assert index.top_k(["unknown"], 5) == []
    assert index.top_k([], 5) == []


def test_top_k_ties_keep_document_order() -> None:
    """Equal scores are returned in document order."""
    index = BM25Index.build([["a"], ["a"], ["a"]])
    assert [document for document, _ in index.top_k(["a"], 3)] == [0, 1, 2]


def iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Intersection over union of two character ranges."""
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / union


@pytest.fixture(scope="module")
def corpus_index() -> Tuple[List[Chunk], BM25Index]:
    """Chunk the whole corpus once and build its index."""
    chunks: List[Chunk] = []
    for path in list_corpus_files("data/raw"):
        text = read_text_file(path)
        kind = kind_for_path(path)
        assert text is not None and kind is not None
        chunks.extend(chunk_file(path, text, kind, 2000))
    documents = [document_tokens(c.file_path, c.text) for c in chunks]
    return chunks, BM25Index.build(documents)


@pytest.mark.parametrize(
    "name, minimum", [("dataset_docs_public.json", 0.80),
                      ("dataset_code_public.json", 0.50)]
)
def test_recall_at_5(corpus_index: Tuple[List[Chunk], BM25Index],
                     name: str, minimum: float) -> None:
    """Recall@5 on the public datasets reaches the subject thresholds."""
    chunks, index = corpus_index
    path = "data/datasets/AnsweredQuestions/" + name
    with open(path, encoding="utf-8") as file:
        dataset = RagDataset.model_validate_json(file.read())
    found = 0
    start = time.perf_counter()
    for item in dataset.rag_questions:
        assert isinstance(item, AnsweredQuestion)
        source = item.sources[0]
        reference = (source.first_character_index,
                     source.last_character_index)
        for document, _ in index.top_k(tokenize(item.question), 5):
            chunk = chunks[document]
            span = (chunk.first_character_index, chunk.last_character_index)
            if (chunk.file_path == source.file_path
                    and iou(reference, span) >= 0.05):
                found += 1
                break
    elapsed = time.perf_counter() - start
    assert found / len(dataset.rag_questions) >= minimum
    assert elapsed < 45