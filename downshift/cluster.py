"""Group requests into task clusters so each task type gets its own verdict."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from .ingest import Record


@dataclass
class ClusterModel:
    vectorizer: TfidfVectorizer | None
    kmeans: KMeans | None
    names: dict[int, str]
    labels_mode: bool = False
    label_to_id: dict[str, int] | None = None

    def predict(self, texts: list[str]) -> list[int]:
        if self.kmeans is None or self.vectorizer is None:
            return [0] * len(texts)
        return self.kmeans.predict(self.vectorizer.transform(texts)).tolist()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "cluster"


def _label(r: Record, group_by: str) -> str | None:
    if group_by == "step":
        return f"step-{r.step}" if r.step else r.meta.get("task")
    return r.meta.get("task")


def cluster_records(
    records: list[Record], k: int | None = None, group_by: str = "auto", max_k: int = 8
) -> tuple[list[int], ClusterModel]:
    """Return a cluster id per record plus the fitted model (used later for routing).

    group_by: "auto" clusters prompt text; "task" uses meta.task labels; "step" uses agent step names.
    """
    if group_by not in ("auto", "task", "step"):
        raise ValueError("group_by must be auto, task or step")
    if group_by != "auto" and not all(_label(r, group_by) for r in records):
        raise ValueError(f"--group-by {group_by} needs a label on every record")
    if group_by != "auto":
        names_sorted = sorted({_label(r, group_by) for r in records})
        label_to_id = {n: i for i, n in enumerate(names_sorted)}
        ids = [label_to_id[_label(r, group_by)] for r in records]
        # still fit a text model so the runtime router can classify new prompts
        vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
        X = vec.fit_transform([r.prompt_text for r in records])
        centers = np.vstack([np.asarray(X[np.array(ids) == i].mean(axis=0)) for i in range(len(names_sorted))])
        km = KMeans(n_clusters=len(names_sorted), init=centers, n_init=1, max_iter=1).fit(X)
        names = {i: _slug(n) for n, i in label_to_id.items()}
        return ids, ClusterModel(vec, km, names, labels_mode=True, label_to_id=label_to_id)

    texts = [r.prompt_text for r in records]
    if len(records) < 4:
        return [0] * len(records), ClusterModel(None, None, {0: "all-requests"})

    vec = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    X = vec.fit_transform(texts)

    if k is None:
        best_k, best_score = 2, -1.0
        for cand in range(2, min(max_k, len(records) - 1) + 1):
            km = KMeans(n_clusters=cand, n_init=10, random_state=0).fit(X)
            score = silhouette_score(X, km.labels_, sample_size=min(2000, len(records)), random_state=0)
            if score > best_score:
                best_k, best_score = cand, score
        k = best_k

    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    terms = np.array(vec.get_feature_names_out())
    overall = km.cluster_centers_.mean(axis=0)
    names: dict[int, str] = {}
    for i, center in enumerate(km.cluster_centers_):
        # name a cluster by the words that set it apart from the others, not just its most common words
        distinct = center - overall
        top = [t for t in terms[np.argsort(distinct)[::-1]] if " " not in t and not t.isdigit()][:2]
        name = _slug("-".join(top)) or f"cluster-{i}"
        names[i] = name if name not in names.values() else f"{name}-{i}"
    return km.labels_.tolist(), ClusterModel(vec, km, names)
