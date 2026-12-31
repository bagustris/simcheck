import hashlib
import os

import numpy as np
from tqdm import tqdm
from llama_cpp import Llama

from pdf_utils import extract_text, chunk_text


def load_model(model_path: str) -> Llama:
    """Load and return a llama.cpp model in embedding mode."""
    return Llama(
        model_path=model_path,
        embedding=True,
        n_ctx=512,
        n_gpu_layers=0,
        verbose=False,
    )


def embed_chunks(model: Llama, chunks: list[str]) -> np.ndarray:
    """Return (N, dim) float32 array of L2-normalised embeddings for each chunk."""
    embeddings = []
    for chunk in chunks:
        result = model.embed(chunk)
        vec = np.array(result, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        embeddings.append(vec)
    return np.stack(embeddings, axis=0)


def split_to_fit(model: Llama, text: str) -> list[str]:
    """Halve text until every part fits in the model's batch of 512 tokens.

    Llama.embed() silently ignores the tokens after that. 400 English words are often
    more than 512 tokens, and a "word" of Japanese can be a whole paragraph.
    """
    if len(text) < 2 or len(model.tokenize(text.encode("utf-8"))) <= model.n_batch:
        return [text]
    words = text.split()
    if len(words) > 1:
        middle = len(words) // 2
        halves = [" ".join(words[:middle]), " ".join(words[middle:])]
    else:
        middle = len(text) // 2
        halves = [text[:middle], text[middle:]]
    return [part for half in halves for part in split_to_fit(model, half)]


def document_vector(model: Llama, chunks: list[str]) -> np.ndarray:
    """Return a single (dim,) float32 vector via mean pooling over chunk embeddings."""
    parts = [part for chunk in chunks for part in split_to_fit(model, chunk)]
    chunk_vecs = embed_chunks(model, parts)
    mean_vec = chunk_vecs.mean(axis=0)
    norm = np.linalg.norm(mean_vec)
    if norm > 0:
        mean_vec = mean_vec / norm
    return mean_vec.astype(np.float32)


def document_labels(pdf_paths: list[str]) -> list[str]:
    """Return one unique label per PDF.

    The label is the filename. Where two folders hold the same filename (this year's
    and last year's report.pdf), those files are labelled folder/filename, or with the
    whole path if that is still ambiguous.
    """
    names = [os.path.basename(p) for p in pdf_paths]
    with_folder = [
        f"{os.path.basename(os.path.dirname(os.path.abspath(p)))}/{name}"
        for p, name in zip(pdf_paths, names)
    ]
    labels = []
    for path, name, longer in zip(pdf_paths, names, with_folder):
        if names.count(name) == 1:
            labels.append(name)
        elif with_folder.count(longer) == 1:
            labels.append(longer)
        else:
            labels.append(os.path.abspath(path))
    return labels


def model_id(model_path: str) -> str:
    """Fingerprint a model file, so vectors of another model are not reused.

    Hashing all of a multi-GB file on every run is slow, so hash its size, the start
    (GGUF metadata) and 64 KiB at 64 evenly spaced places up to the end. The gaps are
    1/64 of the file, less than one layer in most models, so other weights are noticed.
    """
    size = os.path.getsize(model_path)
    block, samples = 64 * 1024, 64
    digest = hashlib.sha256(str(size).encode())
    with open(model_path, "rb") as f:
        digest.update(f.read(1024 * 1024))
        for i in range(1, samples + 1):
            f.seek(max(size - block, 0) * i // samples)
            digest.update(f.read(block))
    return digest.hexdigest()


def cache_key(pdf_path: str, model: str = "") -> str:
    """Cache key of a PDF: its content and the model, not its name."""
    with open(pdf_path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return f"{digest}-{model}" if model else digest


def _read_cache(path: str | None) -> dict[str, np.ndarray]:
    if not path or not os.path.exists(path):
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_or_compute(
    model: Llama,
    pdf_paths: list[str],
    cache_path: str,
    readonly_cache_path: str | None = None,
    model_name: str = "",
) -> dict[str, np.ndarray]:
    """Return {label: vector} dict, see document_labels().

    Resolution order per file:
      1. readonly_cache_path (e.g. additional_dir/embeddings_cache.npz) — never written to.
      2. cache_path (output/embeddings_cache.npz) — read and updated.
      3. Compute from scratch and save to cache_path.

    Cached vectors are found by file content and model_name, so an edited PDF, another
    PDF with the same name or another model is never given an old vector. A PDF without
    text, or one that cannot be read, gets a zero vector: it is similar to nothing,
    instead of identical to every other PDF without text.
    """
    readonly_cache = _read_cache(readonly_cache_path)
    rw_cache = _read_cache(cache_path)

    labels = document_labels(pdf_paths)
    keys = [cache_key(p, model_name) for p in pdf_paths]
    known = {**rw_cache, **readonly_cache}

    result: dict[str, np.ndarray | None] = {
        label: known.get(key) for label, key in zip(labels, keys)
    }
    to_compute = [
        (path, label, key)
        for path, label, key in zip(pdf_paths, labels, keys)
        if key not in known
    ]

    if to_compute:
        for pdf_path, label, key in tqdm(to_compute, desc="Embedding", unit="doc"):
            try:
                chunks = chunk_text(extract_text(pdf_path))
            except (RuntimeError, ValueError) as exc:  # damaged or password-protected
                print(f"Warning: cannot read {label} ({exc}), it cannot be compared.")
                continue
            if not chunks:
                print(f"Warning: no text in {label} (a scan?), it cannot be compared.")
                continue
            result[label] = rw_cache[key] = document_vector(model, chunks)

        # Save updated rw cache
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, **rw_cache)

    dim = next((v.shape for v in result.values() if v is not None), (1,))
    return {
        label: np.zeros(dim, dtype=np.float32) if vec is None else vec
        for label, vec in result.items()
    }
