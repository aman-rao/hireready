"""Text embeddings with the shared bi-encoder (spec 6.2 / 7.2, owner: A).

embed() is the function in spec 6.2. It must produce exactly the vectors the
Chroma index was built with, so it makes the same call Part B's bridge made:
SentenceTransformer.encode() with normalize_embeddings=True. Vectors are unit
length, so a dot product is the cosine similarity.

embed_document() embeds text longer than the model's input limit, such as a
whole resume, as one vector: it embeds overlapping windows and averages them.
The FNN is trained and served on these vectors, so both must use it unchanged.
"""

import numpy as np

from app.encoders.models import get_embedder

BATCH_SIZE = 32  # sentence-transformers' default; the index was built with it
OVERLAP_TOKENS = 32  # tokens shared by consecutive windows, so no phrase is only seen cut in half


def pooling_description() -> str:
    """How embed_document() pools, for the FNN's saved metadata (a changed method means retraining)."""
    return f"windows of {_window_tokens()} tokens, {OVERLAP_TOKENS} overlap, token-weighted mean, L2-normalised"


def embed(texts: list[str]) -> list[list[float]]:
    """Spec 6.2. One unit-length vector (384 floats for MiniLM) per text, in input order.

    Inputs longer than the model's limit (256 word pieces for MiniLM) are cut
    off by the model; for whole documents such as resumes, use embed_document().
    """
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


def embed_document(text: str) -> list[float]:
    """One unit-length vector for a text of any length.

    The text is split into windows that each fit the model (254 word pieces for
    MiniLM, whose 256-token limit includes two special tokens), overlapping by
    OVERLAP_TOKENS and ending on word boundaries. Each window is embedded with
    embed(); the vectors are averaged, weighted by window length so a short
    final window doesn't count as much as a full one, then scaled back to unit
    length. Text that fits in one window gives the same vector as embed([text]).

    Raises ValueError if the text is empty.
    """
    return embed_documents([text])[0]


def embed_documents(texts: list[str]) -> list[list[float]]:
    """embed_document() for many texts at once, with the same results.

    Windows from all texts are embedded together in batches, which is much
    faster than one text at a time (used to embed the FNN training set).
    Raises ValueError naming the first empty text.
    """
    if isinstance(texts, str):
        raise TypeError("embed_documents() takes a list of strings")
    per_text = [_windows(t) for t in texts]
    for i, windows in enumerate(per_text):
        if not windows:
            raise ValueError(f"embed_document() needs non-empty text (text {i} is empty)")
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
    """Content tokens per window: the model's limit minus the [CLS] and [SEP] tokens it adds."""
    return get_embedder().max_seq_length - 2


def _windows(text: str) -> list[tuple[str, int]]:
    """Split text into (window text, token count) pairs that fit the model, cut at word starts."""
    tokenizer = get_embedder().tokenizer
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offsets = encoding["offset_mapping"]
    n = len(offsets)
    if n == 0:
        return []
    # A window may only start or end at a token that begins a word, never inside one.
    word_start = [not t.startswith("##") for t in tokenizer.convert_ids_to_tokens(encoding["input_ids"])]
    size = _window_tokens()

    def snap_back(i: int, floor: int) -> int:
        """The nearest word start at or before i, but not at or before floor."""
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
