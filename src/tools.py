"""三個工具（CLAUDE.md §4、§5）。

- lookup_code / check_case_codes：查核用，182 項特定目的代碼精確查表
- check_article：裁決用，條號是否存在且未刪除 → 只回 True/False
- check_quote：裁決用，引文是否真的出現在該段 → 只回 True/False（用 QuoteBook 代號，裁決看不到引文）
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Corpus, cn_to_int, normalize_article_ref, normalize_text, split_article_ref

# ---------------------------------------------------------------------------
# 名稱相似度
# ---------------------------------------------------------------------------


def _bigrams(s: str) -> set[str]:
    s = normalize_text(s)
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def name_similarity(a: str, b: str) -> float:
    """Dice 係數（字元 bigram）；一方包含另一方時視為 1.0。"""
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 1.0
    x, y = _bigrams(a), _bigrams(b)
    return 2 * len(x & y) / (len(x) + len(y))


MATCH_THRESHOLD = 0.6


# ---------------------------------------------------------------------------
# 從條款抽出特定目的代碼
# ---------------------------------------------------------------------------

_CN = "○〇零一二三四五六七八九"
# 寫法一：名稱（040）—— 文件 B
_PAT_NAME_THEN_CODE = re.compile(r"([^；;，,。\n（(]+?)\s*[（(]\s*([0-9０-９]{3})\s*[）)]")
# 寫法二：○八八 名稱 ／ 一三五、名稱 —— 文件 D（行首，且前面不是 C）
_PAT_CODE_THEN_NAME = re.compile(rf"^\s*[-*]?\s*(?<!C)([{_CN}]{{3}}|[0-9]{{3}})\s*[、 　]\s*(.+?)\s*$", re.M)


@dataclass
class CodeMention:
    code: int
    name: str
    raw: str


def extract_purpose_codes(text: str) -> list[CodeMention]:
    """抽出條款中出現的「代碼＋名稱」。個資類別（C 開頭）不抽。"""
    found: list[CodeMention] = []
    for m in _PAT_CODE_THEN_NAME.finditer(text):
        code = cn_to_int(m.group(1))
        if code is not None:
            found.append(CodeMention(code, m.group(2).strip(), m.group(0).strip()))
    for m in _PAT_NAME_THEN_CODE.finditer(text):
        code = cn_to_int(m.group(2))
        name = re.sub(r"^(包含|包括|以及|及|與|、)", "", m.group(1).strip())
        if code is not None:
            found.append(CodeMention(code, name, m.group(0).strip()))
    return found


def lookup_code(code: int, name: str, corpus: Corpus) -> dict:
    """查核用：代碼查表。回傳是否存在、名稱是否相符、建議的正確代碼。"""
    official = corpus.purposes.get(code)
    result = {"code": f"{code:03d}", "stated_name": name, "exists": official is not None,
              "official_name": official, "match": False, "suggested_code": None}
    if official is not None:
        result["match"] = name_similarity(name, official) >= MATCH_THRESHOLD
    if not result["match"]:
        best = max(corpus.purposes.items(), key=lambda kv: name_similarity(name, kv[1]))
        if name_similarity(name, best[1]) >= 0.4:
            result["suggested_code"] = f"{best[0]:03d}"
    return result


def check_case_codes(text: str, corpus: Corpus) -> list[dict]:
    """查核用：一次檢查一段條款裡所有目的代碼。"""
    return [dict(lookup_code(m.code, m.name, corpus), raw=m.raw) for m in extract_purpose_codes(text)]


# ---------------------------------------------------------------------------
# 裁決用工具：只回 True/False
# ---------------------------------------------------------------------------

def check_article(article_ref: str, corpus: Corpus) -> bool:
    """條號存在於語料且不是（刪除）；有寫項、款時，該項、款也要存在。"""
    norm = normalize_article_ref(article_ref)
    if not norm:
        return False
    base, item, clause = split_article_ref(norm)
    art = corpus.articles.get(base)
    if art is None or art.deleted:
        return False
    if item is not None and item not in art.items:
        return False
    if clause is not None and clause not in art.items.get(item or 1, {}):
        return False
    return True


def _resolve_paragraph_text(paragraph_id: str, corpus: Corpus) -> str | None:
    ch = corpus.chunk_by_id(paragraph_id)
    if ch is not None:
        return ch.full_text()
    norm = normalize_article_ref(paragraph_id)   # 例如 個資法-第8條-1-3 → 用整條比對
    if norm:
        base, _, _ = split_article_ref(norm)
        art = corpus.articles.get(base)
        if art:
            return art.text
    return None


def quote_in_paragraph(paragraph_id: str, quote: str, corpus: Corpus) -> bool:
    """引文是否出現在該段。正規化後比對；有刪節號時各片段都要出現。"""
    text = _resolve_paragraph_text(paragraph_id, corpus)
    if text is None or not quote or not quote.strip():
        return False
    hay = normalize_text(text)
    parts = [normalize_text(p) for p in re.split(r"…+|\.{3,}|⋯+", quote)]
    parts = [p for p in parts if p]
    return bool(parts) and all(p in hay for p in parts)


class QuoteBook:
    """把執行代理的引文編成代號（Q1、Q2…）。裁決只看得到代號與段落 ID，看不到引文內容。"""

    def __init__(self):
        self._quotes: dict[str, dict] = {}

    def add(self, paragraph_id: str, text: str, owner: str = "execution_agent") -> str:
        qid = f"Q{len(self._quotes) + 1}"
        self._quotes[qid] = {"paragraph_id": paragraph_id, "text": text, "owner": owner}
        return qid

    def public_list(self) -> list[dict]:
        """給裁決看的清單：只有代號、段落 ID、提出者。"""
        return [{"quote_id": q, "paragraph_id": v["paragraph_id"], "owner": v["owner"]}
                for q, v in self._quotes.items()]

    def check_quote(self, quote_id: str, corpus: Corpus) -> bool:
        q = self._quotes.get(quote_id)
        if q is None:
            return False
        return quote_in_paragraph(q["paragraph_id"], q["text"], corpus)

    def to_dict(self) -> dict:
        return dict(self._quotes)
