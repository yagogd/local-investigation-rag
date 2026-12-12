"""Measure the SQLite index store on a synthetic corpus.

Usage: python scripts/bench_store.py [--passages 20000] [--dim 1024] [--dir PATH]

Builds a synthetic store (random text and random vectors), then times loading
the rows and vector matrix and running hybrid queries (dense over every passage
plus persistent FTS5 BM25 for each query variant). The embedding client is a
local fake, so timings exclude the Ollama embedding call.
"""

import argparse
import random
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from research_rag.config import Config
from research_rag.hashing import sha256
from research_rag.local import LocalResearch
from research_rag.store import IndexStore, embedding_key

FINGERPRINT = ("research", "bge-m3:latest", "bench-digest")


class FakeClient:
    def __init__(self, dim: int):
        self.rng = np.random.default_rng(1)
        self.dim = dim

    def models(self):
        return {FINGERPRINT[1]: FINGERPRINT[2]}

    def embed(self, model, texts, *, cpu=False):
        return self.rng.normal(size=(len(texts), self.dim)).astype(np.float32).tolist()

    def chat(self, model, system, prompt, schema):
        return {"queries": [prompt + " rewrite", "consulta reescrita " + prompt]}


def build(path: Path, passages: int, dim: int) -> float:
    rng = random.Random(7)
    vocabulary = [f"term{i}" for i in range(8000)] + ["drift", "window", "detector", "stream", "accuracy"]
    rows, vectors = [], {}
    generator = np.random.default_rng(3)
    for i in range(passages):
        reference = f"{('zotero', 'notes', 'code')[i % 3]}:doc{i // 10}"
        title = f"Document {i // 10} " + " ".join(rng.choices(vocabulary, k=4))
        text = f"{title}\n" + " ".join(rng.choices(vocabulary, k=180))
        digest = sha256(text)
        rows.append({"reference": reference, "title": title, "coverage": "full_text", "item_type": None,
                     "word_offset": 1 + 145 * (i % 10), "text": text, "hash": digest,
                     "section": "Results", "page": i % 30})
        vectors[digest] = generator.normal(size=dim).astype(np.float32)
    meta = {"version": 1, "fingerprint": list(FINGERPRINT), "embedding_key": embedding_key(FINGERPRINT),
            "indexed_at": "bench"}
    started = time.perf_counter()
    IndexStore(path).publish(rows, meta, embeddings=vectors)
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passages", type=int, default=20000)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--dir", type=Path, default=None)
    args = parser.parse_args()
    directory = args.dir or Path(tempfile.mkdtemp(prefix="research-rag-bench-"))
    path = directory / "index.db"
    if path.exists():
        path.unlink()
    publish = build(path, args.passages, args.dim)
    print(f"store: {path} ({path.stat().st_size / 2**20:.0f} MiB)")
    print(f"publish {args.passages} passages: {publish:.2f} s")

    backend = LocalResearch(Config(backend_type="ollama"), path, FakeClient(args.dim))
    started = time.perf_counter()
    backend._read_index()
    rows_time = time.perf_counter() - started
    started = time.perf_counter()
    backend._vectors()
    matrix_time = time.perf_counter() - started
    print(f"load rows: {rows_time * 1000:.0f} ms, load+normalize matrix: {matrix_time * 1000:.0f} ms")

    queries = [
        "How does the drift detector compare two windows of the stream",
        "accuracy of the stream window detector",
        "term12 term7 detector drift",
        "Which papers study window detectors?",
    ]
    timings = {"bm25 (1 variant)": [], "search (dense)": [], "search_expanded": [], "retrieve_passages": []}
    for query in queries * 3:
        started = time.perf_counter()
        backend._bm25(query, 40)
        timings["bm25 (1 variant)"].append(time.perf_counter() - started)
        started = time.perf_counter()
        backend.search(query, limit=5)
        timings["search (dense)"].append(time.perf_counter() - started)
        started = time.perf_counter()
        backend.search_expanded(query, limit=5)
        timings["search_expanded"].append(time.perf_counter() - started)
        started = time.perf_counter()
        backend.retrieve_passages(query)
        timings["retrieve_passages"].append(time.perf_counter() - started)
    for name, values in timings.items():
        print(f"{name}: median {statistics.median(values) * 1000:.0f} ms, max {max(values) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
