"""三個代理的節點（CLAUDE.md §3、§4、§5、§7）。

節點：
  execution_agent      執行代理（每輪 1 次 LLM）
  verification_query   查核第 1 段：自己產生查詢（看不到執行的任何輸出）
  verification_judge   查核第 2 段：用自己的證據比對執行的結論與條號
  adjudicator_select   裁決第 1 段：自己選要用工具查哪些條號、哪些引文代號
  adjudicator_decide   裁決第 2 段：依工具結果判斷、決定 next

每個節點只透過 view_for_*() 取自己被允許看的欄位，再交給 prompts.build_*()。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import prompts
from .corpus import CaseDoc, Corpus, normalize_article_ref
from .llm import Backend, CallBudget, call_json
from .tools import QuoteBook, check_article, check_case_codes

CONCLUSIONS = {"合規", "不合規", "需人工覆核"}
VERDICTS = {"成立", "不成立", "存疑"}
NEXTS = {"end", "execution_agent", "verification_agent", "both"}

# 執行代理的檢索查詢：依 §4-B 三項要件由程式固定產生（只用於執行代理，不涉及查核的獨立性）
EXEC_QUERIES = [
    "個資法第8條 向當事人蒐集個人資料 應明確告知事項",
    "得免為告知的情形",
    "特種個人資料 病歷 醫療 健康檢查 不得蒐集",
    "健康檢查之個人資料 定義",
    "特定目的 代碼",
]
EXEC_K = 3          # 每個查詢取幾段
VERIFY_K_LAW = 2    # 查核：每個查詢取法規幾段
VERIFY_K_CASE = 3   # 查核：每個查詢取受測條款幾段
LEAK_N = 15         # 洩漏判定：≥15 字的子字串（CLAUDE.md §3.2）


# ---------------------------------------------------------------------------
# 執行環境
# ---------------------------------------------------------------------------

@dataclass
class Ctx:
    """跑一題需要的物件（不放進 State，避免序列化問題）。"""

    corpus: Corpus
    case: CaseDoc
    backend: Backend
    exec_retriever: object
    verify_retriever: object
    budget: CallBudget = field(default_factory=CallBudget)
    quotebook: QuoteBook = field(default_factory=QuoteBook)
    trace: list[dict] = field(default_factory=list)

    def log(self, node: str, rnd: int, **data):
        self.trace.append({"step": len(self.trace) + 1, "node": node, "round": rnd, **data})


def new_state(case: CaseDoc) -> dict:
    return {
        "case_key": case.key,
        "round": 1,
        "exec": {"history": [], "current": None, "snippets": {}},
        "verify": {"history": [], "current": None, "queries": [], "all_queries": [],
                   "evidence": {}, "code_checks": []},
        "adj": {"history": [], "current": None, "tool_results": []},
        "questions": {"execution_agent": [], "verification_agent": []},
        "next": None,
        "final": None,
    }


# ---------------------------------------------------------------------------
# 洩漏判定（隔離測試與查核輸出驗證共用）
# ---------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def find_leak(target: str, foreign_texts: list[str], allowed_texts: list[str] = (), n: int = LEAK_N) -> str | None:
    """foreign_texts 中任一長度 n 的子字串出現在 target、且不在 allowed_texts 中 → 回傳該子字串。"""
    t = _norm(target)
    allowed = "\u0000".join(_norm(a) for a in allowed_texts)
    for src in foreign_texts:
        s = _norm(src)
        for i in range(0, max(len(s) - n + 1, 0)):
            piece = s[i:i + n]
            if piece in t and piece not in allowed:
                return piece
    return None


# ---------------------------------------------------------------------------
# view_for_*：每個節點被允許看的欄位
# ---------------------------------------------------------------------------

def _norm_articles(arts) -> list[str]:
    out = []
    for a in arts or []:
        n = normalize_article_ref(str(a))
        out.append(n or str(a))
    return out


def view_for_execution(state: dict, ctx: Ctx) -> dict:
    ex = state["exec"]
    return {
        "case_key": ctx.case.key,
        "case_text": ctx.case.full_text(),                       # 執行代理可以看條款全文
        "law_snippets": list(ex["snippets"].values()),            # 自己檢索到的法規片段
        "questions": state["questions"]["execution_agent"],       # 第 2 輪：裁決的查證問題
        "previous": _exec_public(ex["current"]) if ex["current"] else None,
    }


def view_for_verify_query(state: dict, ctx: Ctx) -> dict:
    """查核第 1 段：沒有任何執行代理的輸出（結論、條號、引文都沒有）。"""
    return {
        "case_key": ctx.case.key,
        "case_title": ctx.case.title,
        "questions": state["questions"]["verification_agent"],
        "previous_queries": state["verify"]["all_queries"],
    }


def view_for_verify_judge(state: dict, ctx: Ctx) -> dict:
    """查核第 2 段：自己的證據＋執行的結論與條號（沒有執行的原文）。"""
    v, ex = state["verify"], state["exec"]["current"]
    return {
        "case_key": ctx.case.key,
        "queries": v["queries"],
        "evidence": list(v["evidence"].values()),
        "code_checks": v["code_checks"],
        "exec_conclusion": ex["conclusion"],
        "exec_articles": _norm_articles(ex["articles"]),
        "questions": state["questions"]["verification_agent"],
    }


def view_for_adjudicator(state: dict, ctx: Ctx, tool_results: list | None = None) -> dict:
    """裁決：雙方的結論、條號、段落 ID、爭點、引文代號；看不到任何原文。"""
    ex, v = state["exec"]["current"], state["verify"]["current"]
    view = {
        "round": state["round"],
        "exec_conclusion": ex["conclusion"],
        "exec_articles": _norm_articles(ex["articles"]),
        "exec_paragraph_ids": ex.get("paragraph_ids", []),
        # 只列執行代理「這一輪」的引文代號（上一輪的引文已被新結論取代）
        "quotes": [q for q in ctx.quotebook.public_list() if q["quote_id"] in set(ex.get("quote_ids", []))],
        "verify_verdict": v["verdict"],
        "verify_basis_found": v.get("basis_found"),
        "verify_basis_supports": v.get("basis_supports"),
        "verify_basis_comment": v.get("basis_comment", ""),
        "verify_articles": _norm_articles(v.get("articles", [])),
        "verify_evidence_ids": v.get("evidence_ids", []),
        "defects": v.get("defects", []),
        "previous": state["adj"]["current"] and {k: state["adj"]["current"].get(k)
                                                  for k in ("next", "questions", "basis_articles", "reason")},
    }
    if tool_results is not None:
        view["tool_results"] = tool_results
    return view


def _exec_public(ex: dict) -> dict:
    return {k: ex.get(k) for k in ("conclusion", "articles", "paragraph_ids", "reason")}


# ---------------------------------------------------------------------------
# 驗證函式
# ---------------------------------------------------------------------------

def _v_exec(obj: dict) -> str | None:
    if obj.get("conclusion") not in CONCLUSIONS:
        return f"conclusion 必須是 {sorted(CONCLUSIONS)}"
    if not isinstance(obj.get("articles"), list) or not isinstance(obj.get("quotes"), list):
        return "articles、quotes 必須是陣列"
    valid_quotes = []
    bad_quote = None
    for q in obj["quotes"]:
        if not isinstance(q, dict) or "paragraph_id" not in q or "text" not in q:
            return "quotes 每則要有 paragraph_id 與 text"
        qt = str(q["text"]).strip()
        if qt.endswith(("：", ":")) or len(_norm(qt)) < MIN_QUOTE_CHARS:
            bad_quote = qt
        else:
            valid_quotes.append(q)
    if not valid_quotes and bad_quote is not None:
        return (f"引文「{bad_quote}」只是欄位標題或太短，不算引文；"
                "請照抄該欄位後面的實際內容")
    obj["quotes"] = valid_quotes
    if obj["conclusion"] != "合規" and any(_EXEMPT.search(str(a)) for a in obj["articles"]):
        return ("個資法第8條第2項是「免告知事由」，不是應告知的六事項；"
                "六事項缺漏請引用第8條第1項第X款")
    return None


MIN_QUOTE_CHARS = 4
_EXEMPT = re.compile(r"第\s*8\s*條\s*第\s*2\s*項\s*第|8條-2-|第八條第二項第")

_YESNO = re.compile(r"(嗎|呢)[？?]?$|(是否|有沒有|是不是|能否|可否).*[？?]$")


def _make_v_verify_query(previous: list[str]):
    prev = {_norm(p) for p in previous}

    def _v(obj: dict) -> str | None:
        err = _v_verify_query(obj)
        if err or not prev:
            return err
        repeated = [q for q in obj["queries"] if _norm(q) in prev]
        if len(repeated) * 2 > len(obj["queries"]):
            return f"這一輪的查詢大多和上一輪相同：{repeated}；請針對裁決提出的爭點改寫新的查詢"
        return None
    return _v


def _v_verify_query(obj: dict) -> str | None:
    qs = obj.get("queries")
    if not isinstance(qs, list) or not qs or not all(isinstance(q, str) and q.strip() for q in qs):
        return "queries 必須是非空的字串陣列"
    bad = [q for q in qs if _YESNO.search(q.strip())]
    if bad:
        return f"不可用是非題：{bad}"
    only_article = [q for q in qs if re.fullmatch(r"[\s個人資料保護法施行細則第條項款0-9０-９一二三四五六七八九十百零○〇之§-]+", q.strip())]
    if only_article:
        return f"查詢不可只有條號：{only_article}"
    return None


_CN_DIGITS = str.maketrans("○〇零一二三四五六七八九", "00012345678 9".replace(" ", ""))


def _cn_digits(s) -> str:
    """把國字數字（○八八）轉成阿拉伯數字（088），方便比對代碼。"""
    return str(s).translate(_CN_DIGITS)


def _make_v_verify_judge(own_ids: set[str], foreign_texts: list[str], own_texts: list[str],
                         bad_codes: list[str] = (), exec_conclusion: str = ""):
    def _v(obj: dict) -> str | None:
        # 小模型常把 verdict 寫成自己的結論（合規／不合規／需人工覆核）。
        # 這只是格式混淆：保留它自己的結論，再換算成對初審的判定（同結論＝成立，不同＝不成立）。
        if obj.get("verdict") in CONCLUSIONS and exec_conclusion:
            obj["own_conclusion"] = obj["verdict"]
            obj["verdict"] = "成立" if obj["verdict"] == exec_conclusion else "不成立"
            obj["verdict_normalized"] = True
        if obj.get("verdict") not in VERDICTS:
            return f"verdict 必須是 {sorted(VERDICTS)}"
        ev = obj.get("evidence_ids", [])
        if not isinstance(ev, list) or any(e not in own_ids for e in ev):
            return "evidence_ids 只能填你自己查到的片段 ID"
        defects = obj.get("defects", [])
        if not isinstance(defects, list):
            return "defects 必須是陣列"
        for d in defects:
            # 爭點不得貼原文（避免透過裁決間接洩漏）：任何 ≥15 字的原文子字串都不行
            leak = find_leak(str(d), own_texts + foreign_texts)
            if leak:
                return f"defects 不可貼原文（偵測到「{leak}」）；請改用簡短描述或只列三位數代碼，不要照抄長句"
        bc = str(obj.get("basis_comment") or "")
        if bc:
            leak_bc = find_leak(bc, own_texts + foreign_texts)
            if leak_bc:
                return f"basis_comment 不可貼原文（偵測到「{leak_bc}」）；請改用簡短摘要"
        if bad_codes and not any("代碼" in _cn_digits(d) or any(c in _cn_digits(d) for c in bad_codes)
                                 for d in defects):
            return (f"你的代碼查表工具查到不符的代碼 {sorted(set(bad_codes))}，"
                    "這屬於「蒐集之目的」未明確載明，defects 必須寫出來")
        return None
    return _v


def _make_v_adj_select(qids: set[str]):
    def _v(obj: dict) -> str | None:
        arts, quotes = obj.get("check_article", []), obj.get("check_quote", [])
        if not isinstance(arts, list) or not isinstance(quotes, list):
            return "check_article、check_quote 必須是陣列"
        valid_quotes = [q for q in quotes if q in qids]
        bad = [q for q in quotes if q not in qids]
        if bad and not arts and not valid_quotes:
            return f"沒有這些引文代號：{bad}；本輪可用引文代號：{sorted(qids)}"
        obj["check_quote"] = valid_quotes
        if not arts and not valid_quotes:
            return "至少要查一項"
        return None
    return _v


def _v_adj_decide(obj: dict) -> str | None:
    if obj.get("next") not in NEXTS:
        return f"next 必須是 {sorted(NEXTS)}"
    if not isinstance(obj.get("consistent"), bool):
        return "consistent 必須是 true/false"
    if obj["next"] == "end":
        f = obj.get("final")
        if not isinstance(f, dict) or f.get("conclusion") not in CONCLUSIONS:
            return "next=end 時 final.conclusion 必填"
    elif not obj.get("questions"):
        return "next 不是 end 時必須寫 questions"
    return None


# ---------------------------------------------------------------------------
# 節點
# ---------------------------------------------------------------------------

def execution_agent(state: dict, ctx: Ctx) -> dict:
    rnd = state["round"]
    ex = state["exec"]
    # 執行代理自己的檢索（語意檢索），只收法規與代碼表段落
    q_texts = [q["question"] for q in state["questions"]["execution_agent"]]
    queries = EXEC_QUERIES + q_texts
    for q in queries:
        for h in ctx.exec_retriever.search(q, k=EXEC_K):
            if not h.id.startswith("文件"):
                ex["snippets"].setdefault(h.id, {"id": h.id, "title": h.title, "text": h.text})
    # 第 2 輪若裁決查證問題點名具體三位數特定目的代碼（如 088、147），從公用法規代碼表補入該代碼定義，避免語意檢索漏撈數字代碼
    for q in q_texts:
        for code in re.findall(r"(?<![A-Za-z0-9])([0-9]{3})(?![0-9])", _cn_digits(q)):
            ch = ctx.corpus.chunk_by_id(f"特定目的-{code}")
            if ch is not None:
                ex["snippets"].setdefault(ch.id, {"id": ch.id, "title": ch.title, "text": ch.text})
    view = view_for_execution(state, ctx)
    obj = call_json(ctx.backend, ctx.budget, "execution_agent", prompts.build_execution(view), _v_exec)
    obj["paragraph_ids"] = sorted({q["paragraph_id"] for q in obj["quotes"]})
    obj["quote_ids"] = [ctx.quotebook.add(q["paragraph_id"], q["text"]) for q in obj["quotes"]]
    if ex["current"]:
        ex["history"].append(ex["current"])
    ex["current"] = obj
    state["questions"]["execution_agent"] = []
    ctx.log("execution_agent", rnd, retriever=ctx.exec_retriever.name, queries=queries,
            retrieved_ids=list(ex["snippets"]), output=obj)
    return state


def verification_query(state: dict, ctx: Ctx) -> dict:
    rnd = state["round"]
    v = state["verify"]
    view = view_for_verify_query(state, ctx)
    obj = call_json(ctx.backend, ctx.budget, "verification_query", prompts.build_verify_query(view),
                    _make_v_verify_query(view["previous_queries"]))
    v["queries"] = [q.strip() for q in obj["queries"]]
    v["all_queries"] += v["queries"]
    # 用查核自己的 BM25 檢索；不使用任何執行代理的輸出
    for q in v["queries"]:
        for h in ctx.verify_retriever.search(q, k=VERIFY_K_LAW, k_case=VERIFY_K_CASE):
            v["evidence"].setdefault(h.id, {"id": h.id, "title": h.title, "text": h.text})
    # 代碼查表工具：掃描「任務指定的受測條款」中所有目的代碼（任務輸入本身，不是執行代理的輸出）
    checks = []
    for ch in ctx.case.chunks:
        for r in check_case_codes(ch.text, ctx.corpus):
            checks.append(dict(r, paragraph_id=ch.id))
            if not r["match"]:   # 代碼不符的段落列為查核自己的證據
                v["evidence"].setdefault(ch.id, {"id": ch.id, "title": ch.title, "text": ch.text})
    v["code_checks"] = checks
    ctx.log("verification_query", rnd, retriever=ctx.verify_retriever.name, queries=v["queries"],
            evidence_ids=list(v["evidence"]), code_checks=v["code_checks"], output=obj)
    return state


def verification_judge(state: dict, ctx: Ctx) -> dict:
    rnd = state["round"]
    v = state["verify"]
    view = view_for_verify_judge(state, ctx)
    own_texts = [e["text"] for e in v["evidence"].values()]
    foreign = [s["text"] for s in state["exec"]["snippets"].values()]
    bad_codes = [c["code"] for c in v["code_checks"] if not c["match"]]
    validate = _make_v_verify_judge(set(v["evidence"]), foreign, own_texts, bad_codes,
                                    exec_conclusion=state["exec"]["current"]["conclusion"])
    obj = call_json(ctx.backend, ctx.budget, "verification_judge", prompts.build_verify_judge(view), validate)
    if v["current"]:
        v["history"].append(v["current"])
    v["current"] = obj
    state["questions"]["verification_agent"] = []
    ctx.log("verification_judge", rnd, output=obj)
    return state


def adjudicator_select(state: dict, ctx: Ctx) -> dict:
    rnd = state["round"]
    view = view_for_adjudicator(state, ctx)
    qids = {q["quote_id"] for q in view["quotes"]}
    obj = call_json(ctx.backend, ctx.budget, "adjudicator_select", prompts.build_adj_select(view),
                    _make_v_adj_select(qids))
    results = []
    for ref in obj.get("check_article", []):
        results.append({"tool": "check_article", "arg": ref, "result": check_article(ref, ctx.corpus)})
    for qid in obj.get("check_quote", []):
        results.append({"tool": "check_quote", "arg": qid, "result": ctx.quotebook.check_quote(qid, ctx.corpus)})
    state["adj"]["tool_results"] = results
    ctx.log("adjudicator_select", rnd, output=obj, tool_results=results)
    return state


def adjudicator_decide(state: dict, ctx: Ctx) -> dict:
    rnd = state["round"]
    adj = state["adj"]
    view = view_for_adjudicator(state, ctx, tool_results=adj["tool_results"])
    obj = call_json(ctx.backend, ctx.budget, "adjudicator_decide", prompts.build_adj_decide(view), _v_adj_decide)
    if adj["current"]:
        adj["history"].append(adj["current"])
    if not obj.get("reason"):
        obj["reason"] = obj.get("reasoning", "")
    adj["current"] = obj
    state["next"] = obj["next"]
    # 把查證問題分給被點名的代理（第 2 輪用）；只分給 next 有點名的代理
    called = {"execution_agent": {"execution_agent"}, "verification_agent": {"verification_agent"},
              "both": {"execution_agent", "verification_agent"}, "end": set()}[obj["next"]]
    for q in obj.get("questions") or []:
        to = q.get("to", "both")
        targets = ["execution_agent", "verification_agent"] if to == "both" else [to]
        for t in targets:
            if t in called:
                state["questions"][t].append({"question": q.get("question", ""),
                                              "articles": _norm_articles(q.get("articles", []))})
    ctx.log("adjudicator_decide", rnd, output=obj)
    return state
