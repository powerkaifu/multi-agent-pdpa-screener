"""階段 5 測試：LangGraph 流程、路由、信心值、降級輸出、軌跡（CLAUDE.md §5.4、§7）。"""

import json

import pytest

from src.corpus import load_corpus
from src.graph import run_case
from tests.mock_scripts import (AS_OUT, EXEC_OUT, FINAL_REVIEW, VJ_OUT, base_script, decide, make_ctx)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


def run(corpus, script):
    ctx, _ = make_ctx(script, corpus=corpus)
    res = run_case(ctx, save=False)
    roles = [h["role"] for h in ctx.backend.history]
    return res, roles, ctx


AGREE_FINAL = {"conclusion": "不合規", "articles": ["個資法第8條第1項第2款"], "disputed_paragraph_ids": ["文件B-告知-§1.1"]}


def test_round1_agree_high_confidence(corpus):
    script = base_script([decide("end", final=AGREE_FINAL, consistent=True)])
    res, roles, _ = run(corpus, script)
    f = res["final"]
    assert f["path"] == "round1_agree" and f["confidence"] == "高" and f["conclusion"] == "不合規"
    assert res["calls"]["main"] == 5          # 執行1＋查核2＋裁決2


def test_round1_agree_on_review_is_medium(corpus):
    script = base_script([decide("end", final=FINAL_REVIEW, consistent=True)])
    res, _, _ = run(corpus, script)
    assert res["final"]["path"] == "round1_agree" and res["final"]["confidence"] == "中"


def test_only_execution_rerun(corpus):
    script = base_script([decide("execution_agent"), decide("end", final=FINAL_REVIEW, consistent=True)])
    res, roles, _ = run(corpus, script)
    assert roles.count("execution_agent") == 2
    assert roles.count("verification_query") == 1      # 查核不重新檢索
    assert roles.count("verification_judge") == 2
    assert res["final"]["path"] == "round2_agree" and res["final"]["confidence"] == "中"


def test_only_verification_rerun(corpus):
    script = base_script([decide("verification_agent"), decide("end", final=FINAL_REVIEW, consistent=True)])
    res, roles, _ = run(corpus, script)
    assert roles.count("execution_agent") == 1
    assert roles.count("verification_query") == 2
    assert res["final"]["path"] == "round2_agree"


def test_both_then_escalate(corpus):
    """情境一的預期路徑：兩輪仍不一致 → 程式強制轉人工覆核，附雙方依據。"""
    res, roles, _ = run(corpus, base_script([decide("both"), decide("both")]))
    f = res["final"]
    assert f["path"] == "escalated" and f["conclusion"] == "需人工覆核" and f["confidence"] == "中"
    assert f["rounds"] == 2
    assert res["calls"]["main"] == 10
    assert f["exec_basis"]["articles"] and f["verify_basis"]["articles"]       # 附雙方依據（老師 §1.2）
    assert {"文件B-告知-§1.2", "文件B-告知-§2"} <= set(f["disputed_paragraph_ids"])


def test_adopt_side_requires_tool_confirmation(corpus):
    """有工具確認一方引文不實（Q2=False）→ 可以直接採信另一方。"""
    script = base_script([decide("end", final=FINAL_REVIEW, consistent=False)])
    res, _, _ = run(corpus, script)
    assert res["final"]["path"] == "adopt_side" and res["final"]["confidence"] == "中"


def test_adopt_side_without_tool_is_blocked(corpus):
    """沒有工具確認不實卻要採信一方 → 程式改為雙方重查（老師條件三）。"""
    script = base_script([decide("end", final=FINAL_REVIEW, consistent=False),
                          decide("end", final=FINAL_REVIEW, consistent=True)])
    script["adjudicator_select"] = [{"check_article": ["個資法第6條"], "check_quote": []}]
    res, roles, _ = run(corpus, script)
    assert res["overrides"] and "改為雙方重查" in res["overrides"][0]
    assert res["final"]["rounds"] == 2 and res["final"]["path"] == "round2_agree"


def test_json_failure_degrades(corpus):
    script = base_script([decide("both")])
    script["verification_judge"] = ["亂碼"]
    res, _, _ = run(corpus, script)
    f = res["final"]
    assert f["path"] == "degraded" and f["confidence"] == "低" and f["conclusion"] == "需人工覆核"
    assert "AgentFailure" in f["reason"]


def test_trace_has_required_items(corpus):
    """CLAUDE.md §7.3：查詢原文、證據 ID、工具呼叫、LLM 原始輸出、呼叫次數。"""
    res, _, _ = run(corpus, base_script([decide("both"), decide("both")]))
    vq = [s for s in res["trace"] if s["node"] == "verification_query"]
    assert vq and vq[0]["queries"] and vq[0]["evidence_ids"]
    assert res["retriever_logs"]["verification_agent"][0]["retriever"] == "bm25"
    tools = [s for s in res["trace"] if s["node"] == "adjudicator_select"]
    assert tools and tools[0]["tool_results"]
    assert any(c["role"] == "adjudicator_decide" and c["output"] for c in res["llm_calls"])
    assert "prompt" not in res["llm_calls"][0]                 # 預設不存提示，軌跡較小
    assert res["calls"]["main"] <= 10 and res["calls"]["total"] <= 16
    json.dumps(res, ensure_ascii=False)                          # 可以寫成 JSON


def test_run_py_default_mock(corpus, tmp_path, monkeypatch):
    """python run.py --backend mock --retriever bm25 可以直接跑。"""
    import run as runner
    from src.graph import make_ctx as graph_ctx
    ctx = graph_ctx("B", "mock", corpus=corpus, exec_retriever="bm25")
    res = run_case(ctx, save=False)
    assert res["final"]["path"] == "escalated"
    assert "查核代理自己發出的查詢" in runner.summarize(res)
