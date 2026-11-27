"""Checkpoint tests for phase 4: searching questions and datasets."""

from pathlib import Path
from typing import Tuple

import pytest

from src.dataset_io import load_dataset
from src.index_store import build_index
from src.models import (
    MAX_SOURCE_LENGTH,
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    UnansweredQuestion,
)
from src.retriever import Retriever


@pytest.fixture
def small_retriever(tmp_path: Path) -> Retriever:
    """A retriever over a tiny corpus of three files."""
    corpus = tmp_path / "raw"
    corpus.mkdir()
    (corpus / "lora.md").write_text(
        "# LoRA\n\nLoad LoRA adapters at runtime.\n", encoding="utf-8")
    (corpus / "cache.md").write_text(
        "# Cache\n\nThe prefix cache stores blocks.\n", encoding="utf-8")
    (corpus / "server.py").write_text(
        "def start_server(port):\n    return port\n", encoding="utf-8")
    return Retriever(build_index(str(corpus), 2000))


def test_retrieve_returns_ids_and_scores(small_retriever: Retriever) -> None:
    """retrieve gives (chunk number, score) pairs, best first."""
    results = small_retriever.retrieve("How do I load a LoRA adapter?", 3)
    assert len(results) == 1
    chunk_id, score = results[0]
    assert small_retriever.index.chunks[chunk_id].file_path.endswith(
        "lora.md")
    assert score > 0


def test_search_returns_minimal_sources(small_retriever: Retriever) -> None:
    """search gives plain MinimalSource objects, without chunk text."""
    sources = small_retriever.search("prefix cache blocks", 3)
    assert len(sources) == 1
    assert type(sources[0]) is MinimalSource
    assert sources[0].file_path.endswith("cache.md")
    assert sources[0].first_character_index == 0


@pytest.mark.parametrize("query, k", [("", 5), ("xylophone", 5),
                                      ("what is it", 5), ("lora", 0),
                                      ("lora", -1)])
def test_search_degenerate(small_retriever: Retriever, query: str,
                           k: int) -> None:
    """Empty, unknown or stopword-only queries and k <= 0 give no sources."""
    assert small_retriever.search(query, k) == []


def test_search_question_keeps_id(small_retriever: Retriever) -> None:
    """The result carries the question's id and text unchanged."""
    question = UnansweredQuestion(question_id="abc", question="start server")
    result = small_retriever.search_question(question, 2)
    assert result.question_id == "abc"
    assert result.question == "start server"
    assert result.retrieved_sources[0].file_path.endswith("server.py")


def test_search_dataset(small_retriever: Retriever) -> None:
    """One result per question, in dataset order, with the requested k."""
    dataset = RagDataset(rag_questions=[
        UnansweredQuestion(question_id="1", question="lora adapters"),
        UnansweredQuestion(question_id="2", question="xylophone"),
        UnansweredQuestion(question_id="3", question="cache blocks"),
    ])
    results = small_retriever.search_dataset(dataset, 7)
    assert results.k == 7
    assert [r.question_id for r in results.search_results] == ["1", "2", "3"]
    assert results.search_results[1].retrieved_sources == []


@pytest.fixture(scope="module")
def corpus_retriever() -> Retriever:
    """A retriever over the whole real corpus."""
    return Retriever(build_index("data/raw", 2000))


def iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Intersection over union of two character ranges."""
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / union


@pytest.mark.parametrize("scope, minimum", [("docs", 0.80), ("code", 0.50)])
def test_unanswered_dataset_recall(corpus_retriever: Retriever, scope: str,
                                   minimum: float) -> None:
    """Searching an UnansweredQuestions dataset reaches the thresholds."""
    name = f"dataset_{scope}_public.json"
    unanswered = load_dataset("data/datasets/UnansweredQuestions/" + name)
    answered = load_dataset("data/datasets/AnsweredQuestions/" + name)
    references = {}
    for item in answered.rag_questions:
        assert isinstance(item, AnsweredQuestion)
        references[item.question_id] = item.sources[0]
    results = corpus_retriever.search_dataset(unanswered, 10)
    found = 0
    for result in results.search_results:
        assert len(result.retrieved_sources) <= 10
        reference = references[result.question_id]
        target = (reference.first_character_index,
                  reference.last_character_index)
        for source in result.retrieved_sources[:5]:
            width = (source.last_character_index
                     - source.first_character_index)
            assert width <= MAX_SOURCE_LENGTH
            span = (source.first_character_index,
                    source.last_character_index)
            if (source.file_path == reference.file_path
                    and iou(target, span) >= 0.05):
                found += 1
                break
    assert found / len(results.search_results) >= minimum