import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path


CORPUS_ROOT = Path(__file__).resolve().parents[3] / "processed_data"
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _load_local_corpus() -> tuple[tuple[str, str, Counter[str], int], ...]:
    if not CORPUS_ROOT.is_dir():
        raise RuntimeError("The bundled processed-data corpus is unavailable")

    documents = []
    for path in sorted(CORPUS_ROOT.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = data.get("chunks")
        if not isinstance(chunks, list):
            raise ValueError(f"Invalid processed-data file: {path.name}")

        source = data.get("filename", path.stem)
        for content in chunks:
            if not isinstance(content, str):
                raise ValueError(f"Invalid chunk in processed-data file: {path.name}")
            tokens = _TOKEN_PATTERN.findall(content.casefold())
            if tokens:
                documents.append((source, content, Counter(tokens), len(tokens)))

    if not documents:
        raise RuntimeError("The bundled processed-data corpus contains no searchable chunks")
    return tuple(documents)


def search_local_knowledge(query: str, limit: int = 8) -> list[dict]:
    if limit <= 0:
        return []

    query_terms = set(_TOKEN_PATTERN.findall(query.casefold()))
    if not query_terms:
        raise ValueError("A local knowledge search requires at least one query term")

    corpus = _load_local_corpus()
    document_count = len(corpus)
    average_length = sum(document[3] for document in corpus) / document_count
    document_frequency = Counter(
        term
        for _, _, frequencies, _ in corpus
        for term in query_terms
        if term in frequencies
    )

    ranked = []
    for source, content, frequencies, length in corpus:
        score = 0.0
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if not term_frequency:
                continue
            inverse_frequency = math.log(
                1
                + (document_count - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            denominator = term_frequency + 1.5 * (
                1 - 0.75 + 0.75 * length / average_length
            )
            score += inverse_frequency * term_frequency * 2.5 / denominator
        if score > 0:
            ranked.append((score, source, content))

    ranked.sort(key=lambda result: result[0], reverse=True)
    if not ranked:
        raise RuntimeError("No local knowledge matched the query while Qdrant is unavailable")

    return [
        {
            "content": content,
            "source": source,
            "score": score,
            "retrieval_source": "local_processed_data",
        }
        for score, source, content in ranked[:limit]
    ]
