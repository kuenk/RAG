"""Building the search index and storing it in data/processed.

The index is saved as four files: the manifest and the chunks as JSON (easy
to inspect), the vocabulary as JSON and the term-frequency matrix as a
compressed sparse .npz file. The BM25 statistics are not stored: they are
recomputed from the matrix when the index is loaded.
"""

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from scipy import sparse
from tqdm import tqdm

from src.bm25 import DEFAULT_B, DEFAULT_K1, BM25Index
from src.chunking import chunk_file
from src.corpus import kind_for_path, list_corpus_files, read_text_file
from src.models import Chunk, IndexManifest
from src.tokenizer import document_tokens

MANIFEST_FILE = "manifest.json"
CHUNKS_FILE = "chunks.json"
VOCABULARY_FILE = "vocabulary.json"
MATRIX_FILE = "term_frequencies.npz"
DEFAULT_CHUNK_OVERLAP = 400


@dataclass
class SearchIndex:
    """Everything a search needs, kept together in memory.

    Attributes:
        manifest: Configuration and identity of the index.
        chunks: The chunks; chunk i is row i of the BM25 matrix.
        bm25: The lexical index over the chunks.
    """

    manifest: IndexManifest
    chunks: List[Chunk]
    bm25: BM25Index


def build_index(corpus_dir: str,
                max_chunk_size: int,
                chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
                k1: float = DEFAULT_K1,
                b: float = DEFAULT_B) -> SearchIndex:
    """Chunk and tokenize the whole corpus and build its BM25 index.

    Files that are not valid UTF-8 are skipped.

    Args:
        corpus_dir: Directory with the raw corpus.
        max_chunk_size: Maximum chunk length in characters.
        chunk_overlap: Overlap between consecutive chunks, in characters.
        k1: BM25 term-frequency saturation parameter.
        b: BM25 length-normalisation parameter.

    Returns:
        The index, with a new random index_version in its manifest.

    Raises:
        FileNotFoundError: If corpus_dir is not an existing directory.
    """
    chunks = []
    for path in tqdm(list_corpus_files(corpus_dir), desc="Chunking"):
        text = read_text_file(path)
        kind = kind_for_path(path)
        if text is None or kind is None:
            continue

        chunks.extend(chunk_file(path,
                                 text,
                                 kind,
                                 max_chunk_size,
                                 chunk_overlap))

    documents = []
    for chunk in tqdm(chunks, desc="Tokenizing"):
        documents.append(document_tokens(chunk.file_path, chunk.text))
    bm25 = BM25Index.build(documents, k1, b)
    manifest = IndexManifest(index_version=str(uuid.uuid4()),
                             max_chunk_size=max_chunk_size,
                             chunk_overlap=chunk_overlap,
                             num_chunks=len(chunks),
                             bm25_k1=k1,
                             bm25_b=b)

    return SearchIndex(manifest, chunks, bm25)


def save_index(index: SearchIndex,
               index_dir: str) -> None:
    """Write the index files, creating index_dir if needed.

    Args:
        index: The index to save.
        index_dir: Directory where the four index files are written.
    """
    directory = Path(index_dir)
    directory.mkdir(parents=True, exist_ok=True)

    with open(directory / CHUNKS_FILE, "w", encoding="utf-8") as file:
        json.dump([chunk.model_dump() for chunk in index.chunks], file)

    with open(directory / VOCABULARY_FILE, "w", encoding="utf-8") as file:
        json.dump(index.bm25.vocabulary, file)

    sparse.save_npz(directory / MATRIX_FILE, index.bm25.term_frequencies)

    with open(directory / MANIFEST_FILE, "w", encoding="utf-8") as file:
        file.write(index.manifest.model_dump_json(indent=2))


def load_index(index_dir: str) -> SearchIndex:
    """Read the index files and rebuild the index in memory.

    Args:
        index_dir: Directory containing the four index files.

    Returns:
        The loaded index.

    Raises:
        FileNotFoundError: If any of the four files is missing.
        pydantic.ValidationError: If the manifest or a chunk is invalid.
        ValueError: If the files do not agree on the number of chunks or
            tokens.
    """

    directory = Path(index_dir)

    for name in (MANIFEST_FILE, CHUNKS_FILE, VOCABULARY_FILE, MATRIX_FILE):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Index file {directory / name} not found;"
                                    f" run index first")

    with open(directory / MANIFEST_FILE, encoding="utf-8") as file:
        manifest = IndexManifest.model_validate_json(file.read())

    with open(directory / CHUNKS_FILE, encoding="utf-8") as file:
        chunk_list = []
        for dicc in json.load(file):
            chunk_list.append(Chunk.model_validate(dicc))

    with open(directory / VOCABULARY_FILE, encoding="utf-8") as file:
        vocabulary: Dict[str, int] = json.load(file)

    matrix = sparse.load_npz(directory / MATRIX_FILE).tocsc()

    if not (manifest.num_chunks == len(chunk_list) == matrix.shape[0]):
        raise ValueError(f"Index files in {directory} do not agree on the "
                         "number of chunks; run index again")

    if len(vocabulary) != matrix.shape[1]:
        raise ValueError(f"Index files in {directory} do not agree on the "
                         "vocabulary size; run index again")

    bm25 = BM25Index(vocabulary, matrix, manifest.bm25_k1, manifest.bm25_b)

    return SearchIndex(manifest, chunk_list, bm25)
