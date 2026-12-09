"""Unit-length text embeddings with the shared bi-encoder (owner: A).

Must match the Chroma index and the FNN's training vectors: changing the call means re-ingesting/retraining.
"""

import numpy as np

from app.encoders.models import get_embedder

BATCH_SIZE = 32  # the index was built with this
OVERLAP_TOKENS = 32  # so no phrase is only seen cut in half


def pooling_description() -> str:
    """Pooling summary saved in the FNN metadata (a change means retraining)."""
    return f"windows of {_window_tokens()} tokens, {OVERLAP_TOKENS} overlap, token-weighted mean, L2-normalised"


def embed(texts: list[str]) -> list[list[float]]:
    """One vector per text; long inputs are truncated by the model (use embed_documents())."""
    if isinstance(texts, str):
        raise TypeError("embed() takes a list of strings; wrap a single text as [text]")
    if not texts:
        return []
    vectors = get_embedder().encode(
        list(texts),
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_documents(texts: list[str]) -> list[list[float]]:
    """One vector per text of any length: token-weighted mean of overlapping windows.

    Raises ValueError on an empty text.
    """
    if isinstance(texts, str):
        raise TypeError("embed_documents() takes a list of strings")
    per_text = [_windows(t) for t in texts]
    for i, windows in enumerate(per_text):
        if not windows:
            raise ValueError(f"embed_documents() needs non-empty text (text {i} is empty)")
    flat = [w for windows in per_text for w, _ in windows]
    vectors = np.asarray(embed(flat)) if flat else np.empty((0, 0))

    pooled, start = [], 0
    for windows in per_text:
        block = vectors[start : start + len(windows)]
        start += len(windows)
        weights = np.asarray([n for _, n in windows], dtype=float)
        mean = (block * weights[:, None]).sum(axis=0) / weights.sum()
        pooled.append((mean / np.linalg.norm(mean)).tolist())
    return pooled


def _window_tokens() -> int:
    """Model limit minus the [CLS] and [SEP] tokens."""
    return get_embedder().max_seq_length - 2


def _windows(text: str) -> list[tuple[str, int]]:
    """(window text, token count) pairs, cut at word starts."""
    tokenizer = get_embedder().tokenizer
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offsets = encoding["offset_mapping"]
    n = len(offsets)
    if n == 0:
        return []
    # Windows never split a word.
    word_start = [not t.startswith("##") for t in tokenizer.convert_ids_to_tokens(encoding["input_ids"])]
    size = _window_tokens()

    def snap_back(i: int, floor: int) -> int:
        """Nearest word start in (floor, i], else i."""
        j = i
        while j > floor and not word_start[j]:
            j -= 1
        return j if j > floor else i

    windows, start = [], 0
    while True:
        end = n if start + size >= n else snap_back(start + size, start + size // 2)
        windows.append((text[offsets[start][0] : offsets[end - 1][1]], end - start))
        if end == n:
            return windows
        start = snap_back(end - OVERLAP_TOKENS, start)
