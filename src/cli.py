"""Command-line interface of the RAG system, exposed through Python Fire."""
from pathlib import Path

from src.dataset_io import load_dataset, save_model, load_search_results
from src.index_store import (DEFAULT_CHUNK_OVERLAP, build_index,
                             load_index, save_index)
from src.models import UnansweredQuestion
from src.retriever import Retriever
from src.evaluation import evaluate as compute_recall


class RagCLI:
    """Commands to index the vLLM corpus, search it and answer questions."""

    def index(self, max_chunk_size: int = 2000,
              chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
              corpus_dir: str = "data/raw",
              index_dir: str = "data/processed") -> None:
        """Chunk the corpus and persist the lexical index.

        Args:
            max_chunk_size: Maximum chunk length in characters (1-2000).
            corpus_dir: Directory containing the raw sources to index.
            index_dir: Directory where the index files are written.
            chunk_overlap: Characters each chunk may share with the
                previous one (0 for contiguous chunks).
        """
        index = build_index(corpus_dir,
                            max_chunk_size,
                            chunk_overlap=chunk_overlap)
        save_index(index, index_dir)
        print(f"Ingestion complete! Indices saver under {index_dir}/")

    def search(self, query: str, k: int = 10,
               index_dir: str = "data/processed") -> None:
        """Print the top-k sources for a single query.

        Args:
            query: Natural-language question.
            k: Number of sources to return.
            index_dir: Directory containing the index files.
        """
        retriever = Retriever(load_index(index_dir))
        unanswered_question = UnansweredQuestion(question=query)
        result = retriever.search_question(unanswered_question, k)
        print(result.model_dump_json(indent=2))

    def search_dataset(self, dataset_path: str, save_directory: str,
                       k: int = 10, index_dir: str = "data/processed") -> None:
        """Search every question of a dataset and save the results.

        Args:
            dataset_path: Path to a RagDataset JSON file.
            save_directory: Directory where the StudentSearchResults JSON
                is written, under the dataset's file name.
            k: Number of sources to return per question.
            index_dir: Directory containing the index files.
        """
        retriever = Retriever(load_index(index_dir))
        dataset = load_dataset(dataset_path)
        results = retriever.search_dataset(dataset, k)
        file_name = Path(dataset_path).name
        path = save_model(results, save_directory, file_name)
        print(f"Saved student_search_results to {path}")

    def answer(self, query: str, k: int = 10,
               index_dir: str = "data/processed") -> None:
        """Answer a single query from the retrieved context.

        Args:
            query: Natural-language question.
            k: Number of sources given to the model as context.
            index_dir: Directory containing the index files.
        """
        raise NotImplementedError

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str,
                       index_dir: str = "data/processed") -> None:
        """Generate answers for previously saved search results.

        Args:
            student_search_results_path: Path to a StudentSearchResults JSON.
            save_directory: Directory where the StudentSearchResultsAndAnswer
                JSON is written, under the input file name.
            index_dir: Directory containing the index files.
        """
        raise NotImplementedError

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> None:
        """Report recall@k of search results against a ground-truth dataset.

        Args:
            student_search_results_path: Path to a StudentSearchResults JSON.
            dataset_path: Path to an AnsweredQuestions RagDataset JSON.
        """
        results = load_search_results(student_search_results_path)
        dataset = load_dataset(dataset_path)
        scores = compute_recall(results, dataset)
        for k, value in scores.items():
            print(f"Recall@{k}: {value:.3f}")

