"""Checkpoint tests for phase 4: reading datasets and writing results."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.dataset_io import load_dataset, load_search_results, save_model
from src.models import MinimalSearchResults, StudentSearchResults

UNANSWERED = "data/datasets/UnansweredQuestions/dataset_docs_public.json"


def test_load_dataset() -> None:
    """A public dataset loads with all its questions and their ids."""
    dataset = load_dataset(UNANSWERED)
    assert len(dataset.rag_questions) == 100
    assert all(item.question_id for item in dataset.rag_questions)


def test_load_missing_dataset() -> None:
    """A missing dataset file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_dataset("data/datasets/does_not_exist.json")


def test_load_malformed_dataset(tmp_path: Path) -> None:
    """A file that is not a valid dataset raises ValidationError."""
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json", encoding="utf-8")
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"questions": []}', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_dataset(str(broken))
    with pytest.raises(ValidationError):
        load_dataset(str(wrong))


def test_save_model_round_trip(tmp_path: Path) -> None:
    """A model is written under its file name and reads back equal."""
    results = StudentSearchResults(
        search_results=[MinimalSearchResults(
            question_id="q1", question="?", retrieved_sources=[])],
        k=5)
    save_directory = tmp_path / "out" / "UnansweredQuestions"
    path = save_model(results, str(save_directory), "dataset.json")
    assert path == save_directory / "dataset.json"
    text = path.read_text(encoding="utf-8")
    assert StudentSearchResults.model_validate_json(text) == results


def test_load_search_results(tmp_path: Path) -> None:
    """Saved search results load back as StudentSearchResults."""
    results = StudentSearchResults(search_results=[], k=3)
    path = save_model(results, str(tmp_path), "results.json")
    assert load_search_results(str(path)) == results


def test_load_search_results_errors(tmp_path: Path) -> None:
    """Missing or malformed results files raise clear exceptions."""
    with pytest.raises(FileNotFoundError):
        load_search_results(str(tmp_path / "missing.json"))
    broken = tmp_path / "broken.json"
    broken.write_text('{"k": "ten"}', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_search_results(str(broken))