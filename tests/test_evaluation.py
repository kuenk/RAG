"""Checkpoint tests for phase 5: recall@k as the moulinette computes it."""

import pytest

from src.evaluation import (
    DEFAULT_KS,
    evaluate,
    is_found,
    overlap_iou,
    recall_at_k,
)
from src.dataset_io import load_dataset
from src.index_store import build_index
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from src.retriever import Retriever


def source(path: str, first: int, last: int) -> MinimalSource:
    """Shorthand to build a MinimalSource."""
    return MinimalSource(file_path=path, first_character_index=first,
                         last_character_index=last)


def test_overlap_iou_values() -> None:
    """IoU is intersection over union, 0 for other files or no overlap."""
    assert overlap_iou(source("a", 0, 100), source("a", 0, 100)) == 1.0
    assert overlap_iou(source("a", 0, 100),
                       source("a", 50, 150)) == pytest.approx(50 / 150)
    assert overlap_iou(source("a", 0, 100), source("a", 100, 200)) == 0.0
    assert overlap_iou(source("a", 0, 100), source("b", 0, 100)) == 0.0


def test_is_found_threshold() -> None:
    """A source counts from an IoU of exactly 0.05."""
    reference = source("a", 0, 100)
    assert is_found(reference, [source("a", 0, 2000)])
    assert not is_found(source("a", 0, 99), [source("a", 0, 2000)])
    assert is_found(reference, [source("b", 0, 100), source("a", 0, 100)])
    assert not is_found(reference, [])


def answered(question_id: str, *sources: MinimalSource) -> AnsweredQuestion:
    """Shorthand to build an AnsweredQuestion."""
    return AnsweredQuestion(question_id=question_id, question="?",
                            sources=list(sources), answer="")


def result(question_id: str, *sources: MinimalSource) -> MinimalSearchResults:
    """Shorthand to build the search results of one question."""
    return MinimalSearchResults(question_id=question_id, question="?",
                                retrieved_sources=list(sources))


DATASET = RagDataset(rag_questions=[
    answered("q1", source("a", 0, 100)),
    answered("q2", source("b", 0, 100)),
    answered("q3", source("c", 0, 100), source("d", 0, 100)),
    answered("q4", source("e", 0, 100)),
])

RESULTS = StudentSearchResults(k=3, search_results=[
    result("q1", source("x", 0, 10), source("y", 0, 10), source("a", 0, 90)),
    result("q2", source("b", 10, 100)),
    result("q3", source("c", 0, 100), source("z", 0, 10)),
    result("unknown", source("a", 0, 100)),
])


@pytest.mark.parametrize("k, expected", [(1, (0 + 1 + 0.5 + 0) / 4),
                                         (3, (1 + 1 + 0.5 + 0) / 4),
                                         (0, 0.0)])
def test_recall_at_k(k: int, expected: float) -> None:
    """Per-question share of found sources, averaged over the dataset.

    q1 is found only at rank 3, q3 has one of its two sources found and
    q4 has no results at all; results for unknown ids are ignored.
    """
    assert recall_at_k(RESULTS, DATASET, k) == pytest.approx(expected)


def test_recall_needs_reference_sources() -> None:
    """A dataset without answered questions cannot be evaluated."""
    dataset = RagDataset(rag_questions=[UnansweredQuestion(question="?")])
    with pytest.raises(ValueError):
        recall_at_k(RESULTS, dataset, 5)


def test_evaluate_all_ks() -> None:
    """evaluate gives one recall per k, matching recall_at_k."""
    scores = evaluate(RESULTS, DATASET)
    assert list(scores) == list(DEFAULT_KS)
    for k, value in scores.items():
        assert value == pytest.approx(recall_at_k(RESULTS, DATASET, k))
    assert list(evaluate(RESULTS, DATASET, [2, 7])) == [2, 7]


@pytest.fixture(scope="module")
def corpus_retriever() -> Retriever:
    """A retriever over the whole real corpus, built once."""
    return Retriever(build_index("data/raw", 2000))


@pytest.mark.parametrize("scope, minimum", [("docs", 0.80), ("code", 0.50)])
def test_real_recall(corpus_retriever: Retriever, scope: str,
                     minimum: float) -> None:
    """The full pipeline reaches the subject thresholds by its own measure."""
    name = f"dataset_{scope}_public.json"
    unanswered = load_dataset("data/datasets/UnansweredQuestions/" + name)
    answers = load_dataset("data/datasets/AnsweredQuestions/" + name)
    scores = evaluate(corpus_retriever.search_dataset(unanswered, 10),
                      answers)
    assert scores[5] >= minimum
    assert scores[1] <= scores[3] <= scores[5] <= scores[10]