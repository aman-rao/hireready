"""FNN training data: download, clean, de-duplicate, split and embed ResuméAtlas (spec 7.3, owner: A).

Dataset choice and the evidence behind it: ResuméAtlas (MIT), raw text, all
role categories (Heakl et al., arXiv:2406.18125). The file is pinned to one
commit and checked by SHA-256, so a changed upstream file fails loudly.

Pipeline (build()):
1. download the pinned CSV into backend/notebooks/.cache/ (git-ignored; the
   data contains personal details and must not be committed)
2. clean each resume with features.prepare_text, the same cleanup used for
   uploaded resumes
3. drop very short texts, exact duplicates (keeping one copy), and texts that
   appear under more than one label
4. embed every resume (features.resume_vectors)
5. drop near-duplicates: resumes with cosine similarity >= NEAR_DUP_COSINE are
   grouped; a group keeps one copy, or none if its labels disagree. Sampled
   pairs above the threshold were the same resume re-OCR'd from another layout,
   so leaving them in would leak copies between train and test.
6. drop classes with fewer than MIN_CLASS_SIZE resumes
7. stratified 80/10/10 train/validation/test split with a fixed seed

Run from backend/:  python -m app.fnn.data
"""

import csv
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from app.fnn.features import feature_metadata, prepare_text, resume_vectors

DATASET_URL = (
    "https://media.githubusercontent.com/media/noran-mohamed/Resume-Classification-Dataset/"
    "53db09770ccb661a49fb2c3970ec7b2e83e5fe51/Dataset.csv"
)
DATASET_SHA256 = "59ba0dcff6fa640c0f7d35edf7f97f0f1eaa789fd72eb6eb793198e5d326c057"

CACHE_DIR = Path(__file__).resolve().parents[2] / "notebooks" / ".cache"
RAW_PATH = CACHE_DIR / "resume_atlas_raw.csv"
PREPARED_PATH = CACHE_DIR / "fnn_dataset.npz"

MIN_TEXT_CHARS = 200
NEAR_DUP_COSINE = 0.95
MIN_CLASS_SIZE = 30
SPLIT = (0.8, 0.1, 0.1)  # train, validation, test
SEED = 42


@dataclass
class PreparedData:
    """Embedded, de-duplicated and split training data. X arrays are float32, y arrays are role names."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    labels: list[str]  # sorted role names
    stats: dict = field(default_factory=dict)  # row counts at each cleaning step
    meta: dict = field(default_factory=dict)  # how the data was made; checked when loading the cache

    def describe(self) -> dict:
        """Where the data came from and how it was split, for the saved model's metadata."""
        return {
            "dataset": "ResuméAtlas (raw text), MIT licence, arXiv:2406.18125",
            "dataset_url": DATASET_URL,
            "dataset_sha256": DATASET_SHA256,
            "cleaning": self.stats,
            "split_sizes": {"train": len(self.y_train), "validation": len(self.y_val), "test": len(self.y_test)},
            "settings": {k: v for k, v in self.meta.items() if k not in ("embedding_model", "pooling", "text_prep")},
        }


# --- Download ---------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(path: Path = RAW_PATH) -> Path:
    """Download the pinned dataset file unless a verified copy is already cached."""
    if path.exists() and _sha256(path) == DATASET_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        with urllib.request.urlopen(DATASET_URL, timeout=120) as response:
            shutil.copyfileobj(response, tmp)
    tmp_path = Path(tmp.name)
    actual = _sha256(tmp_path)
    if actual != DATASET_SHA256:
        tmp_path.unlink()
        raise RuntimeError(
            f"Downloaded dataset checksum {actual} doesn't match the pinned {DATASET_SHA256}. "
            "The upstream file changed; review it before updating DATASET_SHA256."
        )
    tmp_path.replace(path)
    return path


def load_raw(path: Path = RAW_PATH) -> list[tuple[str, str]]:
    """(role, resume text) pairs from the downloaded CSV."""
    csv.field_size_limit(2**31 - 1)  # sys.maxsize overflows a C long on Windows
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [(row["Category"].strip(), row["Text"]) for row in csv.DictReader(f)]


# --- Cleaning and de-duplication --------------------------------------------


def _dedupe_key(text: str) -> str:
    """Text compared for exact duplicates: lower case, punctuation and spacing ignored."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def clean_and_dedupe(records: list[tuple[str, str]]) -> tuple[list[str], list[str], dict]:
    """Clean texts; drop short ones, exact duplicates, and texts seen under several labels."""
    groups: dict[str, list[int]] = defaultdict(list)
    texts = [prepare_text(text) for _, text in records]
    for i, text in enumerate(texts):
        groups[_dedupe_key(text)].append(i)

    keep, short, conflicting, duplicates = [], 0, 0, 0
    for key, members in groups.items():
        if len(key) < MIN_TEXT_CHARS:
            short += len(members)
        elif len({records[i][0] for i in members}) > 1:
            conflicting += len(members)
        else:
            keep.append(members[0])
            duplicates += len(members) - 1
    keep.sort()
    stats = {"raw": len(records), "short": short, "label_conflicts": conflicting, "exact_duplicates": duplicates}
    return [texts[i] for i in keep], [records[i][0] for i in keep], stats


def near_duplicate_groups(X: np.ndarray, threshold: float = NEAR_DUP_COSINE, block: int = 1024) -> np.ndarray:
    """Group id for each row: rows linked by cosine >= threshold share a group (X must be unit-length)."""
    parent = np.arange(len(X))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(X), block):
        sims = X[start : start + block] @ X.T
        rows, cols = np.nonzero(sims >= threshold)
        for r, c in zip(rows + start, cols, strict=True):
            if c > r:  # each pair once, and not a row with itself
                a, b = find(r), find(c)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return np.array([find(i) for i in range(len(X))])


def drop_near_duplicates(X: np.ndarray, labels: list[str], threshold: float = NEAR_DUP_COSINE) -> tuple[np.ndarray, dict]:
    """Indices to keep: one row per near-duplicate group, none from groups whose labels disagree."""
    members: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(near_duplicate_groups(X, threshold)):
        members[int(g)].append(i)
    keep, duplicates, conflicting = [], 0, 0
    for rows in members.values():
        if len({labels[i] for i in rows}) > 1:
            conflicting += len(rows)
        else:
            keep.append(rows[0])
            duplicates += len(rows) - 1
    return np.array(sorted(keep)), {"near_duplicates": duplicates, "near_duplicate_label_conflicts": conflicting}


def split(labels: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/validation/test indices in SPLIT proportions."""
    idx = np.arange(len(labels))
    train, rest = train_test_split(idx, train_size=SPLIT[0], stratify=labels, random_state=seed)
    val_share = SPLIT[1] / (SPLIT[1] + SPLIT[2])
    val, test = train_test_split(rest, train_size=val_share, stratify=labels[rest], random_state=seed)
    return np.sort(train), np.sort(val), np.sort(test)


# --- Build and cache --------------------------------------------------------


def _meta() -> dict:
    return {
        **feature_metadata(),
        "dataset_sha256": DATASET_SHA256,
        "min_text_chars": MIN_TEXT_CHARS,
        "near_dup_cosine": NEAR_DUP_COSINE,
        "min_class_size": MIN_CLASS_SIZE,
        "split": list(SPLIT),
        "seed": SEED,
    }


def build(progress=None) -> PreparedData:
    """Run the whole pipeline (several minutes, mostly embedding) and save the result to PREPARED_PATH."""
    texts, labels, stats = clean_and_dedupe(load_raw(download()))
    X = resume_vectors(texts, progress=progress)

    keep, near_stats = drop_near_duplicates(X, labels)
    stats.update(near_stats)
    X, y = X[keep], np.array(labels)[keep]

    counts = Counter(y.tolist())
    large = np.array([counts[label] >= MIN_CLASS_SIZE for label in y])
    stats["small_class_rows"] = int((~large).sum())
    X, y = X[large], y[large]
    stats["final"] = len(y)

    train, val, test = split(y)
    data = PreparedData(
        X[train], y[train], X[val], y[val], X[test], y[test],
        labels=sorted(set(y.tolist())), stats=stats, meta=_meta(),
    )
    _save(data)
    return data


def _save(data: PreparedData, path: Path = PREPARED_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X_train=data.X_train, y_train=data.y_train,
        X_val=data.X_val, y_val=data.y_val,
        X_test=data.X_test, y_test=data.y_test,
        info=np.array(json.dumps({"labels": data.labels, "stats": data.stats, "meta": data.meta})),
    )


def load_prepared(path: Path = PREPARED_PATH, progress=None) -> PreparedData:
    """The cached prepared data, rebuilt first if it is missing or was made with different settings."""
    if path.exists():
        with np.load(path) as f:
            info = json.loads(str(f["info"]))
            if info["meta"] == _meta():
                arrays = {k: f[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")}
                return PreparedData(**arrays, labels=info["labels"], stats=info["stats"], meta=info["meta"])
    return build(progress=progress)


if __name__ == "__main__":
    def _report(done: int, total: int) -> None:
        print(f"\r  embedded {done}/{total} resumes", end="" if done < total else "\n", flush=True)

    result = build(progress=_report)
    print(json.dumps(result.stats, indent=2))
    print(f"classes: {len(result.labels)} | train {len(result.y_train)} | val {len(result.y_val)} | test {len(result.y_test)}")
