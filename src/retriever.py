"""Searching the index: from a question to its best sources.

retrieve is the single place that ranks chunks; every other method builds
on its (chunk number, score) pairs, so another ranking method can later be
plugged in there without touching the rest.
"""

from typing import List, Tuple

from tqdm import tqdm

from src.index_store import SearchIndex
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from src.tokenizer import tokenize


class Retriever:
    """Answers search requests from a loaded index.

    Attributes:
        index: The search index, loaded once and reused for every query.
    """

    def __init__(self, index: SearchIndex) -> None:
        """Keep the index to search.

        Args:
            index: A built or loaded search index.
        """
        self.index = index

    def retrieve(self, query: str, k: int) -> List[Tuple[int, float]]:
        """Rank the chunks for a query.

        Args:
            query: Natural-language question.
            k: Maximum number of results.

        Returns:
            (chunk number, score) pairs, best first; empty when no chunk
            matches or k <= 0.
        """
        tokens = tokenize(query)
        return self.index.bm25.top_k(tokens, k)

    def search(self, query: str, k: int) -> List[MinimalSource]:
        """Return the locations of the best chunks for a query.

        Args:
            query: Natural-language question.
            k: Maximum number of sources.

        Returns:
            The sources, best first, without the chunk text.
        """
        sources = []
        for chunk_id, _ in self.retrieve(query, k):
            chunk = self.index.chunks[chunk_id]
            sources.append(chunk.to_source())
        return sources

    def search_question(self, question: UnansweredQuestion,
                        k: int) -> MinimalSearchResults:
        """Search one dataset question, keeping its id.

        Args:
            question: A question with its id.
            k: Maximum number of sources.

        Returns:
            The question's id and text with its retrieved sources.
        """
        return MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=self.search(question.question, k))

    def search_dataset(self, dataset: RagDataset,
                       k: int) -> StudentSearchResults:
        """Search every question of a dataset, in order.

        Args:
            dataset: The questions to search.
            k: Maximum number of sources per question.

        Returns:
            One result per question, in dataset order, and the k used.
        """

        search_results = []

        for question in tqdm(dataset.rag_questions, desc="Searching"):
            search_results.append(self.search_question(question, k))

        return StudentSearchResults(search_results=search_results, k=k)
