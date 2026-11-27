"""Recall@k of search results, computed the way the moulinette does it.

A reference source counts as found when one of the first k retrieved
sources is in the same file and overlaps it with an IoU of at least 0.05.
Each question scores the share of its reference sources found, and recall@k
is the mean over the questions of the dataset.
"""

from typing import Dict, List, Sequence

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05
DEFAULT_KS = (1, 3, 5, 10)


def overlap_iou(reference: MinimalSource, retrieved: MinimalSource) -> float:
    """Intersection over union of two character ranges.

    Args:
        reference: A ground-truth source.
        retrieved: A source returned by the search.

    Returns:
        The IoU, between 0 and 1; 0 if the sources are in different files.
    """
    if reference.file_path != retrieved.file_path:
        return 0.0

    ini_common = max(reference.first_character_index,
                     retrieved.first_character_index)
    fin_common = min(reference.last_character_index,
                     retrieved.last_character_index)
    intersection = fin_common - ini_common
    union = (max(0, reference.last_character_index,
                retrieved.last_character_index) -
            min(reference.first_character_index,
                retrieved.first_character_index))

    return intersection/union

def is_found(reference: MinimalSource,
             retrieved: List[MinimalSource]) -> bool:
    """Tell whether a reference source is matched by any retrieved source.

    Args:
        reference: A ground-truth source.
        retrieved: The retrieved sources to look in.

    Returns:
        True if some retrieved source has an IoU >= IOU_THRESHOLD with it.
    """
    for source in retrieved:
        if overlap_iou(reference, source) >= IOU_THRESHOLD:
            return True

    return False


def recall_at_k(results: StudentSearchResults, dataset: RagDataset,
                k: int) -> float:
    """Compute recall@k of search results against a ground-truth dataset.

    Results are matched to questions by question_id. A question without
    results scores 0; results for ids not in the dataset are ignored, and
    so are dataset questions without reference sources.

    Args:
        results: The search results to evaluate.
        dataset: An AnsweredQuestions dataset.
        k: Number of top results of each question to consider.

    Returns:
        The mean, over the answered questions, of the share of their
        reference sources found in their first k results.

    Raises:
        ValueError: If the dataset has no question with reference sources.
    """
    retrieved_by_id: Dict[str, List[MinimalSource]] = {}

    for item in results.search_results:
        retrieved_by_id[item.question_id] = item.retrieved_sources
    total = 0.0
    count = 0

    for item in dataset.rag_questions:
        if not isinstance(item, AnsweredQuestion) or not item.sources:
            continue
        retrieved = retrieved_by_id.get(item.question_id, [])[:k]
        found = 0
        for reference in item.sources:
            if is_found(reference, retrieved):
                found += 1
        count += 1
        total += found / len(item.sources)

    if count == 0:
        raise ValueError("The datase has no questions with reference sources")

    return total / count


def evaluate(results: StudentSearchResults, dataset: RagDataset,
             ks: Sequence[int] = DEFAULT_KS) -> Dict[int, float]:
    """Compute recall@k for several values of k.

    Args:
        results: The search results to evaluate.
        dataset: An AnsweredQuestions dataset.
        ks: The values of k, in the order they are reported.

    Returns:
        k -> recall@k, in the order of ks.
    """
    scores: Dict[int, float] = {}
    for k in ks:
        scores[k] = recall_at_k(results, dataset, k)

    return scores