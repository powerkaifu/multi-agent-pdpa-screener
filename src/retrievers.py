"""兩套獨立的檢索器（CLAUDE.md §4）。

- 執行代理：SemanticRetriever（語意檢索，multilingual-e5-small）
- 查核代理：BM25Retriever（關鍵字檢索，中文用字元 bigram 斷詞）

兩者是不同物件、不同方法，查詢紀錄各自保存，互不共用。
條款的檢索範圍由程式依「任務輸入的文件代號」限定；法規與代碼表全部可搜。
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from .corpus import Chunk, Corpus


@dataclass
class Hit:
    id: str
    score: float
    title: str
    text: str


def _source_chunks(corpus: Corpus, case_key: str | None) -> list[Chunk]:
    """檢索來源：法規＋代碼表＋（限定的）受測條款。空段落不收。"""
    chunks = list(corpus.all_law_chunks())
    if case_key:
        chunks += corpus.cases[case_key].chunks
    return [c for c in chunks if c.text.strip()]


class _BaseRetriever:
    name = "base"

    def __init__(self, corpus: Corpus, case_key: str | None = None):
        self.chunks = _source_chunks(corpus, case_key)
        self.case_key = case_key
        self.log: list[dict] = []   # 每次查詢：{query, ids}

    def search(self, query: str, k: int = 5, k_case: int | None = None) -> list[Hit]:
        """k：法規（含代碼表）取幾段；k_case：受測條款另外取幾段（None 表示混在一起排）。

        分開取的原因（12/09 實測）：法規段落多，混排時受測條款的關鍵段落會被擠出前幾名。
        """
        if k_case is None:
            hits = self._search(query, k)
        else:
            ranked = self._search(query, len(self.chunks))
            hits = ([h for h in ranked if h.id.startswith("文件")][:k_case] +
                    [h for h in ranked if not h.id.startswith("文件")][:k])
        self.log.append({"retriever": self.name, "query": query, "ids": [h.id for h in hits]})
        return hits

    def _search(self, query: str, k: int) -> list[Hit]:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 查核用：BM25（不需要額外套件）
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """中文用字元 bigram，英數字用整個詞。"""
    text = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for part in re.findall(r"[a-z0-9]+|[一-鿿]+", text):
        if re.match(r"[a-z0-9]", part):
            tokens.append(part)
        elif len(part) == 1:
            tokens.append(part)
        else:
            tokens += [part[i:i + 2] for i in range(len(part) - 1)]
    return tokens


class BM25Retriever(_BaseRetriever):
    name = "bm25"

    def __init__(self, corpus: Corpus, case_key: str | None = None, k1: float = 1.5, b: float = 0.3,
                 title_weight: int = 3):
        super().__init__(corpus, case_key)
        self.k1, self.b = k1, b
        # 標題重複 title_weight 次以加重；b 調低，避免短的代碼段落壓過長的條款段落（12/09 調參）
        self.docs = [tokenize(f"{c.title} " * title_weight + c.text) for c in self.chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _search(self, query: str, k: int) -> list[Hit]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [Hit(self.chunks[i].id, scores[i], self.chunks[i].title, self.chunks[i].text)
                for i in order if scores[i] > 0]


# ---------------------------------------------------------------------------
# 執行用：語意檢索（需要 sentence-transformers，在 Colab 執行）
# ---------------------------------------------------------------------------

class SemanticRetriever(_BaseRetriever):
    name = "semantic"
    MODEL = "intfloat/multilingual-e5-small"

    def __init__(self, corpus: Corpus, case_key: str | None = None, model_name: str | None = None):
        super().__init__(corpus, case_key)
        from sentence_transformers import SentenceTransformer  # 延後載入：本機測試不需要
        import numpy as np

        self._np = np
        self.model = SentenceTransformer(model_name or self.MODEL)
        # e5 規定：文件加 "passage: "、查詢加 "query: "
        self.emb = self.model.encode([f"passage: {c.full_text()}" for c in self.chunks],
                                     normalize_embeddings=True, show_progress_bar=False)

    def _search(self, query: str, k: int) -> list[Hit]:
        q = self.model.encode([f"query: {query}"], normalize_embeddings=True)[0]
        scores = self.emb @ q
        order = self._np.argsort(-scores)[:k]
        return [Hit(self.chunks[i].id, float(scores[i]), self.chunks[i].title, self.chunks[i].text)
                for i in order]


def make_exec_retriever(corpus: Corpus, case_key: str, kind: str = "semantic"):
    """執行代理的檢索器。kind="bm25" 只給沒有 GPU／套件時的本機測試用，正式一律 semantic。"""
    if kind == "semantic":
        return SemanticRetriever(corpus, case_key)
    if kind == "bm25":
        r = BM25Retriever(corpus, case_key)
        r.name = "bm25(測試替代)"
        return r
    raise ValueError(kind)


def make_verify_retriever(corpus: Corpus, case_key: str) -> BM25Retriever:
    """查核代理的檢索器：一律 BM25，和執行不同方法。"""
    return BM25Retriever(corpus, case_key)
