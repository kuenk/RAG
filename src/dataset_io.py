"""Reading question datasets and writing result files as JSON."""

from pathlib import Path
from pydantic import BaseModel
from src.models import RagDataset, StudentSearchResults


def load_dataset(dataset_path: str) -> RagDataset:
    """Read and validate a dataset of questions.

    Args:
        dataset_path: Path to a RagDataset JSON file.

    Returns:
        The dataset, with AnsweredQuestion or UnansweredQuestion items.

    Raises:
        FileNotFoundError: If the file does not exist.
        pydantic.ValidationError: If the file is not a valid RagDataset.
    """
    with open(dataset_path, encoding="utf-8") as file:
        return RagDataset.model_validate_json(file.read())


def save_model(model: BaseModel, save_directory: str, file_name: str) -> Path:
    """Write a pydantic model as indented JSON, creating the directory.

    Args:
        model: The model to write, such as a StudentSearchResults.
        save_directory: Directory where the file is written.
        file_name: Name of the file inside save_directory.

    Returns:
        The path of the written file.
    """
    directory = Path(save_directory)
    directory.mkdir(parents=True, exist_ok=True)

    path = directory / file_name

    with open(path, "w", encoding="utf-8") as file:
        file.write(model.model_dump_json(indent=2))

    return path


def load_search_results(results_path: str) -> StudentSearchResults:
    """Read and validate a search results file.

    Args:
        results_path: Path to a StudentSearchResults JSON file.

    Returns:
        The search results.

    Raises:
        FileNotFoundError: If the file does not exist.
        pydantic.ValidationError: If the file is not valid search results.
    """
    with open(results_path, encoding="utf-8") as file:
        return StudentSearchResults.model_validate_json(file.read())

