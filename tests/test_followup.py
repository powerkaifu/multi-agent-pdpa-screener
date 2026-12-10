"""L1 對話追問（「為什麼不行？」「補件後呢？」）單元測試（使用 mock，不耗額度）。"""

from __future__ import annotations

from pathlib import Path

from src.corpus import CASES_DIR, load_corpus
from src.followup import (
    PATCH_PRESETS,
    apply_patch,
    ask_why,
    compare_before_after,
    format_comparison,
    rerun_with_patch,
)
from src.llm import LLMError, MockBackend
from src.retrievers import BM25Retriever
from src.tools import QuoteBook, check_case_codes


def _sample_result() -> dict:
    return {
        "case": "文件D-隱私",
        "backend": "mock",
        "final": {
            "case": "文件D-隱私",
            "conclusion": "需人工覆核",
            "articles": ["個資法-第8條-1-2"],
            "disputed_paragraph_ids": ["文件D-隱私-§2", "文件D-隱私-§11.1"],
            "confidence": "中",
            "path": "escalated",
            "rounds": 2,
            "exec_basis": {"conclusion": "合規", "articles": ["個資法-第8條-1"], "paragraph_ids": ["文件D-隱私-§2"]},
            "verify_basis": {
                "verdict": "不成立",
                "articles": ["個資法-第8條-1-2"],
                "evidence_ids": ["文件D-隱私-§2", "文件D-隱私-§11.1"],
                "defects": ["代碼 088、147、150、173、176 與代碼表不符"],
            },
            "adjudicator_basis_articles": ["個資法-第8條-1-2"],
            "reason": "兩輪後雙方仍不一致，依規定轉人工覆核",
        },
        "trace": [
            {
                "step": 2,
                "node": "verification_query",
                "round": 1,
                "code_checks": [
                    {
                        "paragraph_id": "文件D-隱私-§11.1",
                        "code": "147",
                        "stated_name": "網路購物及其他電子商務服務",
                        "official_name": "漁業行政",
                        "match": False,
                        "suggested_code": "148",
                    }
                ],
            },
            {
                "step": 4,
                "node": "adjudicator_select",
                "round": 1,
                "tool_results": [{"tool": "check_article", "arg": "個資法-第8條-1-2", "result": True}],
            },
        ],
        "retriever_logs": {
            "verification_agent": [{"query": "特定目的代碼表", "ids": ["文件D-隱私-§2", "文件D-隱私-§11.1"]}]
        },
    }


def test_apply_patch_d_fixes_all_5_codes_without_mutating_disk():
    corpus = load_corpus()
    d_path = corpus.cases["文件D-隱私"].path
    orig_disk = d_path.read_text(encoding="utf-8")

    # 補件前：文件 D 共有 5 種錯置代碼
    before_bad = {
        r["code"]
        for ch in corpus.cases["文件D-隱私"].chunks
        for r in check_case_codes(ch.text, corpus)
        if not r["match"]
    }
    assert {"088", "147", "150", "173", "176"}.issubset(before_bad)

    # 套用補件範本
    patched = apply_patch(corpus, "文件D-隱私", PATCH_PRESETS["D_fix_codes"]["patches"])

    # 補件後：代碼查表不符應歸零
    after_bad = {
        r["code"]
        for ch in patched.cases["文件D-隱私"].chunks
        for r in check_case_codes(ch.text, patched)
        if not r["match"]
    }
    assert after_bad == set()

    # 原始 corpus 與磁碟檔案皆未被修改
    orig_still_bad = {
        r["code"]
        for ch in corpus.cases["文件D-隱私"].chunks
        for r in check_case_codes(ch.text, corpus)
        if not r["match"]
    }
    assert orig_still_bad == before_bad
    assert d_path.read_text(encoding="utf-8") == orig_disk


def test_apply_patch_visible_to_bm25_and_check_quote():
    corpus = load_corpus()
    patched = apply_patch(corpus, "文件B-告知", PATCH_PRESETS["B_add_category"]["patches"])

    # 裁決 check_quote 能驗證補件文字
    qb = QuoteBook()
    qid = qb.add("文件B-告知-§2", "健康減碳數據服務相關資料：Apple Health、Google Health Connect 之步行、運動、睡眠等歷史活動紀錄。")
    assert qb.check_quote(qid, patched) is True
    assert qb.check_quote(qid, corpus) is False

    # 查核 BM25 能檢索到補件後的 §2
    bm25 = BM25Retriever(patched, "文件B-告知")
    hits = bm25.search("睡眠 步行 個人資料之類別", k=2, k_case=3)
    assert "文件B-告知-§2" in [h.id for h in hits]


def test_ask_why_normal_and_degraded_fallback():
    res = _sample_result()
    corpus = load_corpus()

    # 正常回覆
    be_ok = MockBackend({"followup_why": ["因為文件D-隱私-§11.1 將網購標成代碼 147，違反個資法第8條第1項第2款。"]})
    out = ask_why(res, "為什麼不行？", be_ok, corpus=corpus)
    assert out["degraded"] is False
    assert "147" in out["answer"]
    assert "個資法-第8條-1-2" in out["cited_articles"]

    # 後端錯誤時優雅降級，不拋例外
    be_fail = MockBackend({"followup_why": [LLMError("模擬 503")]})
    out_deg = ask_why(res, "為什麼不行？", be_fail, corpus=corpus)
    assert out_deg["degraded"] is True
    assert "147" in out_deg["answer"]
    assert "個資法-第8條-1-2" in out_deg["answer"]


def test_rerun_with_patch_end_to_end_mock():
    script = {
        "execution_agent": [{
            "reasoning": "補件後六事項與代碼皆已明確載明，未涉特種個資。",
            "conclusion": "合規",
            "articles": ["個資法第8條第1項"],
            "quotes": [{"paragraph_id": "文件D-隱私-§11.1", "text": "一四八 網路購物及其他電子商務服務"}],
            "reason": "補件後所有代碼與告知事項皆合規。",
        }],
        "verification_query": [{
            "reasoning": "獨立查核特定目的代碼與告知事項。",
            "queries": ["特定目的代碼表", "個人資料之類別列出項目", "利用期間地區對象方式"],
        }],
        "verification_judge": [{
            "reasoning": "補件後所有特定目的代碼均與代碼表相符。",
            "verdict": "成立",
            "basis_found": True,
            "basis_supports": True,
            "basis_comment": "代碼查表全數相符，支持合規結論。",
            "evidence_ids": ["文件D-隱私-§2", "文件D-隱私-§11.1"],
            "defects": [],
            "articles": ["個資法第8條第1項"],
            "reason": "查核確認補件後已無代碼錯置。",
        }],
        "adjudicator_select": [{
            "reasoning": "驗證引用的條號與補件引文 Q1。",
            "check_article": ["個資法-第8條-1"],
            "check_quote": ["Q1"],
        }],
        "adjudicator_decide": [{
            "reasoning": "雙方一致且工具驗證條號與補件引文均為 True。",
            "consistent": True,
            "substantive": False,
            "stronger_side": "none",
            "next": "end",
            "questions": [],
            "basis_articles": ["個資法-第8條-1"],
            "final": {"conclusion": "合規", "articles": ["個資法-第8條-1"], "disputed_paragraph_ids": []},
            "reason": "補件後雙方一致判定合規。",
        }],
    }
    prev = _sample_result()
    out = rerun_with_patch(
        "D",
        PATCH_PRESETS["D_fix_codes"]["patches"],
        MockBackend(script),
        prev_result=prev,
        exec_retriever="bm25",
        save=False,
    )
    comp = out["comparison"]
    assert comp["after"]["conclusion"] == "合規"
    assert comp["after"]["bad_code_count"] == 0
    assert comp["changed"]["conclusion_changed"] is True
    assert "147" in comp["changed"]["resolved_codes"]
    assert "補件前" in format_comparison(comp) or "→" in out["summary"]
