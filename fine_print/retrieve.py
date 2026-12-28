"""Find the passages that answer a question.

Three ideas, each measured in eval/run.py:
  1. Keywords (BM25): good when the question uses the law's own words.
  2. Meaning (embeddings): good when it doesn't ("stolen" vs "unauthorized use").
  3. Cross-references: the Act says complaints must be handled within "the
     prescribed period" and a separate regulation says that is 56 days. Neither
     is a full answer alone, so we follow the link.
"""
from __future__ import annotations

import re
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .corpus import Passage, load

RRF_K = 60          # standard constant for reciprocal rank fusion
LINK_SLOTS = 3      # places in the result list kept for linked passages

STOP = {"a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "do", "does", "for", "from", "get", "gets", "got", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our", "out", "shall", "she", "should", "so", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to", "up", "was", "we", "were", "what", "when", "where", "which", "who", "will", "with", "would", "you", "your"}


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9$][a-z0-9.,]*[a-z0-9]|[a-z0-9]", text.lower())
    return [_stem(w) for w in words if w not in STOP]


def _stem(word: str) -> str:
    for end in ("ations", "ation", "ings", "ing", "ments", "ment", "ies", "es", "ed", "s"):
        if word.endswith(end) and len(word) - len(end) >= 4:
            return word[: -len(end)]
    return word


@lru_cache(maxsize=1)
def _embedder():
    import wordllama
    from wordllama import WordLlama

    # The model and tokenizer ship inside the package. Point the cache at them
    # so nothing is downloaded at run time.
    packaged = Path(wordllama.__file__).parent
    cache = Path.home() / ".cache" / "wordllama"
    for folder in ("weights", "tokenizers"):
        (cache / folder).mkdir(parents=True, exist_ok=True)
        for f in (packaged / folder).glob("l2_supercat*"):
            if not (cache / folder / f.name).exists():
                shutil.copy(f, cache / folder / f.name)
    return WordLlama.load(cache_dir=cache, disable_download=True)


class Index:
    def __init__(self, passages: list[Passage] | None = None):
        self.passages = passages if passages is not None else load()
        self.by_id = {p.id: p for p in self.passages}
        self._pos = {p.id: i for i, p in enumerate(self.passages)}
        self._bm25 = BM25Okapi([tokens(p.searchable) for p in self.passages])
        self._vectors = _embedder().embed([p.searchable for p in self.passages], norm=True)
        self.links = self._find_links()

    # -- the three signals -------------------------------------------------
    def keyword(self, query: str, n: int = 50) -> list[str]:
        scores = self._bm25.get_scores(tokens(query))
        return [self.passages[i].id for i in np.argsort(-scores, kind="stable")[:n] if scores[i] > 0]

    def meaning(self, query: str, n: int = 50) -> list[str]:
        scores = self._vectors @ _embedder().embed([query], norm=True)[0]
        return [self.passages[i].id for i in np.argsort(-scores, kind="stable")[:n]]

    def hybrid(self, queries: str | list[str], n: int = 50) -> list[str]:
        """Merge every ranking by reciprocal rank, so no score scales need tuning."""
        fused: dict[str, float] = defaultdict(float)
        for query in [queries] if isinstance(queries, str) else queries:
            for ranking in (self.keyword(query), self.meaning(query)):
                for rank, pid in enumerate(ranking):
                    fused[pid] += 1 / (RRF_K + rank + 1)
        return sorted(fused, key=lambda pid: -fused[pid])[:n]

    def search(self, queries: str | list[str], k: int = 8) -> list[Passage]:
        """Hybrid search, with the last few places given to cross-referenced passages."""
        ranked = self.hybrid(queries)
        first = queries if isinstance(queries, str) else queries[0]
        base = ranked[: k - LINK_SLOTS]
        linked = {pid for hit in base for pid in self.links.get(hit, ())} - set(base)
        picked = base + self._closest(first, linked)[:LINK_SLOTS]
        picked += [pid for pid in ranked if pid not in picked]
        return [self.by_id[pid] for pid in picked[:k]]

    # -- cross-references --------------------------------------------------
    def _closest(self, query: str, ids: set[str]) -> list[str]:
        q = _embedder().embed([query], norm=True)[0]
        return sorted(ids, key=lambda pid: (-float(self._vectors[self._pos[pid]] @ q), pid))

    def _find_links(self) -> dict[str, set[str]]:
        """Join each regulation to the Bank Act provision it fills in, both ways."""
        links: dict[str, set[str]] = defaultdict(set)
        for p in self.passages:
            if not p.id.startswith("FCPF-"):
                continue
            for section, sub in re.findall(r"\b(627\.\d+)(\(\d+(?:\.\d+)?\))?", p.text):
                for target in (f"BA-{section}{sub}", f"BA-{section}"):
                    if target in self.by_id:
                        links[p.id].add(target)
                        links[target].add(p.id)
                        break
        return links
