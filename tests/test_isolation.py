"""階段 4 測試：資訊隔離（老師 12/09：角色、資訊、檢索都要獨立）。

洩漏定義（CLAUDE.md §3.2）：對方的內容中任一 ≥15 字子字串出現在我方提示，且不在我方合法取得的內容裡。
"""

import pytest

from src import agents
from src.agents import find_leak
from src.corpus import load_corpus
from tests.mock_scripts import (EXEC_ARTICLE, EXEC_MARK, base_script, decide, make_ctx)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def run_round1(corpus, decides=None):
    ctx, state = make_ctx(base_script(decides or [decide("both")]), corpus=corpus)
    for node in (agents.execution_agent, agents.verification_query, agents.verification_judge,
                 agents.adjudicator_select, agents.adjudicator_decide):
        node(state, ctx)
    prompts = {}
    for h in ctx.backend.history:
        prompts.setdefault(h["role"], []).append(h["prompt"])
    return ctx, state, prompts


def test_verify_query_sees_nothing_from_execution(corpus):
    """查核第 1 段：看不到執行的結論、條號、引文、理由 → 「不以條號為起點」由架構保證。"""
    ctx, state, prompts = run_round1(corpus)
    p = prompts["verification_query"][0]
    assert EXEC_MARK not in p
    assert "第20條" not in p and "第 20 條" not in p
    assert "金融爭議處理" not in p and "這句引文" not in p
    assert "初審的結論" not in p


def test_verify_judge_gets_only_conclusion_and_articles(corpus):
    ctx, state, prompts = run_round1(corpus)
    p = prompts["verification_judge"][0]
    assert "合規" in p and "個資法-第20條-1" in p          # 有結論與條號
    assert EXEC_MARK not in p                              # 沒有執行的理由
    assert "這句引文其實不存在於條款" not in p              # 沒有執行的引文


def test_verify_judge_no_exec_snippet_leak(corpus):
    """查核第 2 段：沒有執行檢索到、而查核自己沒取得的原文。"""
    ctx, state, prompts = run_round1(corpus)
    own = [e["text"] for e in state["verify"]["evidence"].values()]
    foreign = [s["text"] for s in state["exec"]["snippets"].values()]
    assert find_leak(prompts["verification_judge"][0], foreign, allowed_texts=own) is None


def test_adjudicator_sees_no_original_text(corpus):
    """裁決兩段：看不到任何引文、法規、條款原文。"""
    ctx, state, prompts = run_round1(corpus)
    all_texts = [c.text for c in corpus.all_law_chunks()] + [c.text for c in ctx.case.chunks]
    all_texts += [q["text"] for q in state["exec"]["current"]["quotes"]]
    for role in ("adjudicator_select", "adjudicator_decide"):
        p = prompts[role][0]
        assert EXEC_MARK not in p
        assert "金融爭議處理" not in p and "這句引文其實不存在於條款" not in p
        assert find_leak(p, all_texts) is None, role


def test_adjudicator_sees_quote_ids_only(corpus):
    ctx, state, prompts = run_round1(corpus)
    p = prompts["adjudicator_select"][0]
    assert '"quote_id": "Q1"' in p and '"quote_id": "Q2"' in p


def test_exec_never_sees_verify_queries(corpus):
    """第 2 輪執行代理：看不到查核的查詢與證據原文，只看到裁決的查證問題。"""
    ctx, state, prompts = run_round1(corpus)
    state["round"] = 2
    agents.execution_agent(state, ctx)
    p2 = [h["prompt"] for h in ctx.backend.history if h["role"] == "execution_agent"][1]
    assert "睡眠步數是否應列入類別欄" in p2                     # 有裁決的查證問題
    for q in state["verify"]["queries"]:
        assert q not in p2                                       # 沒有查核的查詢
    assert "業務目的提到睡眠步數，類別欄沒有列健康資料" not in p2   # 沒有查核的爭點原句


def test_round2_verify_query_no_exec_leak(corpus):
    ctx, state, prompts = run_round1(corpus)
    state["round"] = 2
    agents.verification_query(state, ctx)
    p2 = [h["prompt"] for h in ctx.backend.history if h["role"] == "verification_query"][1]
    assert EXEC_MARK not in p2 and "這句引文" not in p2
    assert "睡眠步數是否應列入類別欄" in p2


# --- 工具與輸出 ---------------------------------------------------------------

def test_adjudicator_tools_called_and_bool(corpus):
    ctx, state, _ = run_round1(corpus)
    res = {(r["tool"], r["arg"]): r["result"] for r in state["adj"]["tool_results"]}
    assert res[("check_article", "個資法第8條第1項第3款")] is True
    assert res[("check_article", EXEC_ARTICLE)] is True
    assert res[("check_quote", "Q1")] is True          # 「金融爭議處理」真的在 §1.1
    assert res[("check_quote", "Q2")] is False         # 假引文


def test_retrievers_are_different_methods(corpus):
    ctx, state, _ = run_round1(corpus)
    assert ctx.verify_retriever.name == "bm25"
    assert ctx.verify_retriever is not ctx.exec_retriever
    assert ctx.verify_retriever.log and all(e["retriever"] == "bm25" for e in ctx.verify_retriever.log)


def test_verify_evidence_found(corpus):
    ctx, state, _ = run_round1(corpus)
    assert {"文件B-告知-§1.2", "文件B-告知-§2"} <= set(state["verify"]["evidence"])


# --- 驗證規則 ----------------------------------------------------------------

def test_verify_query_rejects_yes_no_and_article_only():
    assert agents._v_verify_query({"queries": ["本條款是否合規？"]})
    assert agents._v_verify_query({"queries": ["有沒有列健康資料嗎"]})
    assert agents._v_verify_query({"queries": ["個資法第8條"]})
    assert agents._v_verify_query({"queries": ["個人資料保護法第八條第一項第二款"]})
    assert agents._v_verify_query({"queries": ["類別欄列了哪些資料"]}) is None


def test_verify_judge_rejects_pasted_text(corpus):
    long_text = "您同意提供行動電話、卡號、帳號、出生年月日等資料"
    v = agents._make_v_verify_judge({"x"}, [], [long_text])
    bad = {"verdict": "存疑", "evidence_ids": ["x"], "defects": [long_text]}
    good = {"verdict": "存疑", "evidence_ids": ["x"], "defects": ["類別欄沒列出生日期以外的健康資料"]}
    assert v(bad) and v(good) is None


def test_verify_judge_rejects_foreign_evidence_ids():
    v = agents._make_v_verify_judge({"mine"}, [], [])
    assert v({"verdict": "成立", "evidence_ids": ["not-mine"], "defects": []})


def test_quote_retry_when_adjudicator_invents_quote_id(corpus):
    script = base_script([decide("both")])
    script["adjudicator_select"] = [{"check_article": [], "check_quote": ["Q9"]},
                                    {"check_article": ["個資法第6條"], "check_quote": []}]
    ctx, state = make_ctx(script, corpus=corpus)
    for node in (agents.execution_agent, agents.verification_query, agents.verification_judge,
                 agents.adjudicator_select):
        node(state, ctx)
    assert ctx.budget.retries == 1
    assert state["adj"]["tool_results"] == [{"tool": "check_article", "arg": "個資法第6條", "result": True}]


def test_questions_only_to_called_agents(corpus):
    ctx, state, _ = run_round1(corpus, decides=[decide("verification_agent")])
    assert state["questions"]["execution_agent"] == []
    assert state["questions"]["verification_agent"]


def test_round2_quote_list_only_current(corpus):
    """第 2 輪裁決只看到執行代理這一輪的引文代號。"""
    ctx, state, _ = run_round1(corpus)
    state["round"] = 2
    agents.execution_agent(state, ctx)
    view = agents.view_for_adjudicator(state, ctx)
    assert [q["quote_id"] for q in view["quotes"]] == ["Q3", "Q4"]


def test_code_tool_scans_task_document_for_case_d(corpus):
    """代碼查表工具掃描受測條款全文，文件 D 的錯置段落會列入查核自己的證據。"""
    from tests.mock_scripts import make_ctx as mk, base_script as bs, decide as dc
    ctx, state = mk(bs([dc("both")]), case="D", corpus=corpus)
    agents.verification_query(state, ctx)
    bad = {(c["code"], c["paragraph_id"]) for c in state["verify"]["code_checks"] if not c["match"]}
    assert ("147", "文件D-隱私-§11.1") in bad and ("088", "文件D-隱私-§2") in bad
    assert {"文件D-隱私-§2", "文件D-隱私-§11.1"} <= set(state["verify"]["evidence"])


# ---- 12/09 Qwen 跑文件 D 後新增的檢查 ----

def test_exec_rejects_label_only_quote_and_exemption_article():
    v = agents._v_exec
    base = {"conclusion": "需人工覆核", "articles": ["個資法第8條第1項第2款"],
            "quotes": [{"paragraph_id": "x", "text": "蒐集之目的："}]}
    assert "欄位標題" in v(base)
    ok = dict(base, quotes=[{"paragraph_id": "x", "text": "金融爭議處理"}])
    assert v(ok) is None
    bad_art = dict(ok, articles=["個資法第8條第2項第1款"])
    assert "免告知" in v(bad_art)
    assert v(dict(bad_art, conclusion="合規")) is None


def test_round2_queries_must_change():
    v = agents._make_v_verify_query(["個人資料之類別欄", "特定目的代碼表"])
    assert "相同" in v({"queries": ["個人資料之類別欄", "特定目的代碼表", "健康檢查定義"]})
    assert v({"queries": ["個人資料之類別欄", "業務目的蒐集位置", "健康檢查定義"]}) is None


def test_judge_must_report_code_mismatch():
    v = agents._make_v_verify_judge({"e1"}, [], [], bad_codes=["088"])
    obj = {"verdict": "存疑", "evidence_ids": ["e1"], "defects": ["類別欄未列位置資料"]}
    assert "088" in v(obj)
    assert v(dict(obj, defects=["目的代碼 088 與代碼表名稱不符"])) is None


def test_judge_verdict_written_as_conclusion_is_normalized():
    v = agents._make_v_verify_judge({"e1"}, [], [], exec_conclusion="需人工覆核")
    obj = {"verdict": "需人工覆核", "evidence_ids": ["e1"], "defects": []}
    assert v(obj) is None and obj["verdict"] == "成立" and obj["own_conclusion"] == "需人工覆核"
    obj2 = {"verdict": "不合規", "evidence_ids": ["e1"], "defects": []}
    assert v(obj2) is None and obj2["verdict"] == "不成立"
