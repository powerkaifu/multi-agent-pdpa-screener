"""資料層：讀取法規與條款、切段、段落 ID、代碼表、條號正規化。

規則（見 CLAUDE.md §10、§11）：
- 只讀 `data/`，不寫入。
- 段落 ID 沿用 md 內建標記，例如 `個資法-第8條`、`文件B-告知-§1.2`、`特定目的-147`。
- 法規再細分項、款：`個資法-第8條-1-3`（第 8 條第 1 項第 3 款）。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

# 專案根目錄（05_程式/）與資料夾
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LAWS_DIR = DATA_DIR / "laws"
CASES_DIR = DATA_DIR / "cases"

LAW_FILES = {
    "個資法": "個人資料保護法.md",
    "細則": "個人資料保護法施行細則.md",
}
CODE_FILE = "個人資料保護法之特定目的及個人資料之類別.md"

# 驗收題目的簡稱（CLAUDE.md §12.2）
CASE_ALIASES = {
    "B": "文件B-告知",
    "D": "文件D-隱私",
}

# 法規名稱的各種寫法 → 統一簡稱
LAW_NAME_ALIASES = [
    ("個人資料保護法施行細則", "細則"),
    ("個資法施行細則", "細則"),
    ("施行細則", "細則"),
    ("細則", "細則"),
    ("個人資料保護法", "個資法"),
    ("個資法", "個資法"),
]


# ---------------------------------------------------------------------------
# 資料結構
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """一個可被檢索的段落。"""

    id: str            # 段落 ID，例如 個資法-第8條、文件B-告知-§1.2、特定目的-147
    kind: str          # law／purpose_code／category_code／case
    source: str        # 來源檔名
    title: str         # 標題
    text: str          # 內文（不含標題列）

    def full_text(self) -> str:
        return f"{self.title}\n{self.text}".strip()


@dataclass
class Article:
    """一條法規，含項、款結構，用於條號查核。"""

    law: str                       # 個資法／細則
    number: str                    # "8"、"1-1"
    text: str
    deleted: bool = False
    # 項 → {款: 內文}；項 0 表示條文沒有分款的說明文字
    items: dict[int, dict[int, str]] = field(default_factory=dict)
    item_text: dict[int, str] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.law}-第{self.number}條"


@dataclass
class CaseDoc:
    """一份受測條款。"""

    key: str               # 段落 ID 前綴，例如 文件B-告知
    letter: str            # 文件代號字母，例如 B
    path: Path
    role: str              # 主要受測檔／輔助參照檔
    title: str
    chunks: list[Chunk]

    def full_text(self) -> str:
        """條款全文（給執行代理看），每段前面附段落 ID。"""
        return "\n\n".join(f"[{c.id}] {c.title}\n{c.text}".strip() for c in self.chunks)


# ---------------------------------------------------------------------------
# 中文數字
# ---------------------------------------------------------------------------

_DIGITS = {"○": 0, "〇": 0, "零": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn_to_int(s: str) -> int | None:
    """把中文或阿拉伯數字轉成整數。

    支援兩種寫法：
    - 逐位寫法（代碼表常用）：○八八 → 88、一四七 → 147、一五○ → 150
    - 位值寫法（條號常用）：十五 → 15、二十一 → 21、一百零二 → 102
    """
    if s is None:
        return None
    s = unicodedata.normalize("NFKC", s).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if any(ch in _UNITS for ch in s):
        total, current = 0, 0
        for ch in s:
            if ch in _DIGITS:
                current = _DIGITS[ch]
            elif ch in _UNITS:
                total += (current or 1) * _UNITS[ch]
                current = 0
            else:
                return None
        return total + current
    if all(ch in _DIGITS for ch in s):
        return int("".join(str(_DIGITS[ch]) for ch in s))
    return None


def normalize_text(s: str) -> str:
    """比對用的正規化：NFKC、去掉空白與標點。"""
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"[\s\W_]+", "", s)


# ---------------------------------------------------------------------------
# 法規
# ---------------------------------------------------------------------------

_LAW_HEADER = re.compile(r"^###\s+\[(個資法|細則)-第([0-9]+(?:-[0-9]+)?)條\]\s*(.*)$")
_ITEM_LINE = re.compile(r"^([0-9]+)\.\s*(.*)$")          # 1. 公務機關或……
_CLAUSE_LINE = re.compile(r"^-\s*([一二三四五六七八九十]+)、\s*(.*)$")   # - 一、……


def _parse_article(law: str, number: str, body: str) -> Article:
    art = Article(law=law, number=number, text=body.strip())
    art.deleted = body.strip() in {"（刪除）", "(刪除)"}
    current_item = 1  # 單項條文（沒有「1.」）預設第 1 項
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _ITEM_LINE.match(line)
        if m:
            current_item = int(m.group(1))
            art.item_text[current_item] = m.group(2)
            art.items.setdefault(current_item, {})
            continue
        m = _CLAUSE_LINE.match(line)
        if m:
            clause = cn_to_int(m.group(1))
            art.items.setdefault(current_item, {})[clause] = m.group(2)
            continue
        art.item_text.setdefault(current_item, line)
        art.items.setdefault(current_item, {})
    return art


def load_law(law: str) -> tuple[list[Chunk], dict[str, Article]]:
    """讀一份法規，回傳（條文段落, 條號索引）。"""
    path = LAWS_DIR / LAW_FILES[law]
    chunks: list[Chunk] = []
    articles: dict[str, Article] = {}
    header, buf = None, []

    def flush():
        if header is None:
            return
        _law, number, title = header
        body = "\n".join(buf).strip()
        art = _parse_article(_law, number, body)
        articles[art.id] = art
        chunks.append(Chunk(id=art.id, kind="law", source=path.name, title=title, text=body))

    for line in path.read_text(encoding="utf-8").splitlines():
        m = _LAW_HEADER.match(line)
        if m:
            flush()
            header, buf = (m.group(1), m.group(2), m.group(3).strip()), []
        elif line.startswith("## ") and header is not None:
            flush()  # 章名，結束上一條
            header, buf = None, []
        elif header is not None:
            buf.append(line)
    flush()
    return chunks, articles


# ---------------------------------------------------------------------------
# 特定目的與個資類別代碼表
# ---------------------------------------------------------------------------

_CODE_LINE = re.compile(r"^-\s*\*\*\[(特定目的|個資類別)-(C?[0-9]+)\][^*]*\*\*[：:]\s*(.*)$")


def load_codes() -> tuple[list[Chunk], dict[int, str], dict[str, str]]:
    """回傳（代碼段落, 特定目的 {147: 名稱}, 個資類別 {"C001": 名稱}）。"""
    path = LAWS_DIR / CODE_FILE
    chunks: list[Chunk] = []
    purposes: dict[int, str] = {}
    categories: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _CODE_LINE.match(line.strip())
        if not m:
            continue
        kind, code, name = m.group(1), m.group(2), m.group(3).strip()
        cid = f"{kind}-{code}"
        if kind == "特定目的":
            purposes[int(code)] = name
            chunks.append(Chunk(cid, "purpose_code", path.name, f"目的 {code}", name))
        else:
            categories[code] = name
            chunks.append(Chunk(cid, "category_code", path.name, f"{code}", name))
    return chunks, purposes, categories


# ---------------------------------------------------------------------------
# 個案條款
# ---------------------------------------------------------------------------

_CASE_HEADER = re.compile(r"^(#{2,4})\s+\[(文件[A-E]-[^\]]+)\]\s*(.*)$")
_META_PREFIX = re.compile(r"段落 ID 前綴\*\*：`([^`]+)`")
_META_ROLE = re.compile(r"文件角色\*\*：(\S+?)（")


def load_case_file(path: Path) -> CaseDoc:
    raw = path.read_text(encoding="utf-8")
    prefix = _META_PREFIX.search(raw)
    role = _META_ROLE.search(raw)
    if not prefix:
        raise ValueError(f"找不到段落 ID 前綴：{path}")
    key = prefix.group(1)
    # 去掉中繼資料區塊，避免進到條款內容
    body = re.sub(r"<!-- RAG_METADATA_START -->.*?<!-- RAG_METADATA_END -->", "", raw, flags=re.S)
    lines = body.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else path.stem

    chunks: list[Chunk] = []
    intro: list[str] = []
    header, buf = None, []

    def flush():
        if header is None:
            return
        cid, htitle = header
        chunks.append(Chunk(cid, "case", path.name, htitle, "\n".join(buf).strip()))

    for line in lines[1:]:
        m = _CASE_HEADER.match(line)
        if m:
            flush()
            header, buf = (m.group(2), m.group(3).strip()), []
        elif header is None:
            intro.append(line)
        else:
            buf.append(line)
    flush()

    intro_text = "\n".join(intro).strip()
    if intro_text:
        chunks.insert(0, Chunk(f"{key}-前言", "case", path.name, "前言", intro_text))

    letter = key[2]  # 文件B-告知 → B
    return CaseDoc(key=key, letter=letter, path=path, role=role.group(1) if role else "",
                   title=title, chunks=chunks)


def load_cases() -> dict[str, CaseDoc]:
    """讀所有條款，key 為段落 ID 前綴（例如 文件B-告知）。"""
    docs = {}
    for path in sorted(CASES_DIR.glob("*/*.md")):
        doc = load_case_file(path)
        if doc.key in docs:
            raise ValueError(f"段落 ID 前綴重複：{doc.key}")
        docs[doc.key] = doc
    return docs


def resolve_case(name: str, cases: dict[str, CaseDoc] | None = None) -> CaseDoc:
    """把使用者輸入（B、文件B-告知、B-告知）轉成 CaseDoc。"""
    cases = cases or load_cases()
    key = CASE_ALIASES.get(name, name)
    if not key.startswith("文件"):
        key = "文件" + key
    if key not in cases:
        raise KeyError(f"找不到條款：{name}（可用：{', '.join(sorted(cases))}）")
    return cases[key]


# ---------------------------------------------------------------------------
# 條號正規化
# ---------------------------------------------------------------------------

_NUM = r"[0-9０-９一二三四五六七八九十百零○〇]+"
_ARTICLE_REF = re.compile(
    rf"第\s*({_NUM})(?:-({_NUM}))?\s*條(?:\s*之\s*({_NUM}))?"
    rf"(?:\s*第\s*({_NUM})\s*項)?(?:\s*第\s*({_NUM})\s*款)?"
)


def normalize_article_ref(ref: str, default_law: str = "個資法") -> str | None:
    """把各種條號寫法轉成統一格式。

    例：「個資法第8條第1項第3款」「個人資料保護法第八條第一項第三款」→ 個資法-第8條-1-3
        「施行細則第4條」→ 細則-第4條；「個資法第1-1條」「第一條之一」→ 個資法-第1-1條
    認不出來回傳 None。
    """
    if not ref:
        return None
    s = unicodedata.normalize("NFKC", ref)
    s = s.replace("§", "第").replace(" ", "")
    # 已經是統一格式
    m = re.match(r"^(個資法|細則)-第([0-9]+(?:-[0-9]+)?)條(?:-([0-9]+))?(?:-([0-9]+))?$", s)
    if m:
        out = f"{m.group(1)}-第{m.group(2)}條"
        if m.group(3):
            out += f"-{m.group(3)}"
            if m.group(4):
                out += f"-{m.group(4)}"
        return out

    law = default_law
    for alias, short in LAW_NAME_ALIASES:
        if alias in s:
            law = short
            break
    m = _ARTICLE_REF.search(s)
    if not m:
        return None
    art = cn_to_int(m.group(1))
    sub = cn_to_int(m.group(2) or m.group(3)) if (m.group(2) or m.group(3)) else None
    item = cn_to_int(m.group(4)) if m.group(4) else None
    clause = cn_to_int(m.group(5)) if m.group(5) else None
    if art is None:
        return None
    number = f"{art}-{sub}" if sub else f"{art}"
    out = f"{law}-第{number}條"
    if item:
        out += f"-{item}"
        if clause:
            out += f"-{clause}"
    elif clause:  # 只寫款沒寫項：視為第 1 項
        out += f"-1-{clause}"
    return out


def split_article_ref(norm: str) -> tuple[str, int | None, int | None]:
    """個資法-第8條-1-3 → ("個資法-第8條", 1, 3)"""
    m = re.match(r"^((?:個資法|細則)-第[0-9]+(?:-[0-9]+)?條)(?:-([0-9]+))?(?:-([0-9]+))?$", norm)
    if not m:
        raise ValueError(norm)
    return m.group(1), (int(m.group(2)) if m.group(2) else None), (int(m.group(3)) if m.group(3) else None)


# ---------------------------------------------------------------------------
# 整體載入
# ---------------------------------------------------------------------------

@dataclass
class Corpus:
    law_chunks: list[Chunk]
    articles: dict[str, Article]
    code_chunks: list[Chunk]
    purposes: dict[int, str]
    categories: dict[str, str]
    cases: dict[str, CaseDoc]

    def all_law_chunks(self) -> list[Chunk]:
        """法規＋代碼表段落（檢索器的法規來源）。"""
        return self.law_chunks + self.code_chunks

    def chunk_by_id(self, cid: str) -> Chunk | None:
        for c in self.law_chunks + self.code_chunks:
            if c.id == cid:
                return c
        for doc in self.cases.values():
            for c in doc.chunks:
                if c.id == cid:
                    return c
        return None


def load_corpus() -> Corpus:
    law_chunks, articles = [], {}
    for law in LAW_FILES:
        ch, arts = load_law(law)
        law_chunks += ch
        articles.update(arts)
    code_chunks, purposes, categories = load_codes()
    return Corpus(law_chunks, articles, code_chunks, purposes, categories, load_cases())


if __name__ == "__main__":
    c = load_corpus()
    print(f"法規條文 {len(c.law_chunks)} 條；特定目的 {len(c.purposes)} 項；個資類別 {len(c.categories)} 項")
    print(f"條款 {len(c.cases)} 份：")
    for k, d in c.cases.items():
        print(f"  {k:12s} {d.role:6s} {len(d.chunks):3d} 段  {d.path.name}")
    doc = resolve_case("B", c.cases)
    print(f"\n{doc.key} 段落：")
    for ch in doc.chunks:
        print(f"  [{ch.id}] {ch.title}（{len(ch.text)} 字）")
