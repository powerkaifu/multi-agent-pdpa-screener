"""L3 正式法遵初篩意見書產生器單元測試（0 次 LLM 呼叫）。"""

from __future__ import annotations

import json
from pathlib import Path

from src.corpus import ROOT
from src.report import generate_report_html, generate_report_md, save_report


def _sample_trace() -> dict:
    return {
        "case": "文件D-隱私",
        "case_file": "文件D_隱私權政策.md",
        "backend": "mock",
        "models": ["mock"],
        "run_at": "2026-12-10T16:00:00",
        "seconds": 5.2,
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
                "defects": ["代碼 088、147 與代碼表不符"],
            },
            "adjudicator_basis_articles": ["個資法-第8條-1-2"],
            "reason": "兩輪後雙方仍不一致，依規定轉人工覆核",
        },
        "calls": {"main": 10, "retries": 0, "total": 10},
        "overrides": ["裁決要直接採信一方，但沒有工具確認另一方引用不實→ 轉人工覆核"],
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
                    },
                    {
                        "paragraph_id": "文件D-隱私-§11.1",
                        "code": "135",
                        "stated_name": "資（通）訊服務",
                        "official_name": "資（通）訊服務",
                        "match": True,
                        "suggested_code": None,
                    },
                ],
            },
            {
                "step": 4,
                "node": "adjudicator_select",
                "round": 1,
                "tool_results": [
                    {"tool": "check_article", "arg": "個資法-第8條-1-2", "result": True},
                    {"tool": "check_quote", "arg": "Q1", "result": True},
                ],
            },
        ],
        "retriever_logs": {
            "verification_agent": [{"query": "特定目的代碼表", "ids": ["文件D-隱私-§2", "文件D-隱私-§11.1"]}]
        },
    }


def test_generate_report_md_and_html_sections():
    res = _sample_trace()
    qa = {"question": "為什麼不行？", "answer": "因為代碼 147 對應漁業行政，應改為 148。"}
    comp = {
        "before": {"conclusion": "需人工覆核", "confidence": "中", "path": "escalated", "rounds": 2,
                   "bad_code_count": 1, "bad_codes": ["147"], "articles": ["個資法-第8條-1-2"]},
        "after": {"conclusion": "合規", "confidence": "高", "path": "round1_agree", "rounds": 1,
                  "bad_code_count": 0, "bad_codes": [], "articles": ["個資法-第8條-1"]},
    }
    md = generate_report_md(res, followup_qa=qa, patch_comparison=comp)

    for heading in ("## 一、", "## 二、", "## 三、", "## 四、", "## 五、", "## 六、", "附註：初篩定位與人工覆核聲明"):
        assert heading in md
    assert "147" in md and "148" in md and "漁業行政" in md
    assert "check_article" in md and "特定目的代碼表" in md
    assert "合規" in md

    html_doc = generate_report_html(md)
    assert "<!DOCTYPE html>" in html_doc
    assert "<table>" in html_doc and "漁業行政" in html_doc


def test_save_report_writes_md_and_html(tmp_path: Path):
    res = _sample_trace()
    out = save_report(res, out_dir=tmp_path)
    assert (tmp_path / "report_文件D-隱私_mock.md").exists()
    assert (tmp_path / "report_文件D-隱私_mock.html").exists()
    assert "個資蒐集告知與隱私衝擊初篩意見書" in out["markdown"]


def test_generate_report_from_saved_golden_traces():
    for fn in ("backup_golden_文件B_gemini.json", "backup_golden_文件D_gemini.json"):
        p = ROOT / "outputs" / fn
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            md = generate_report_md(data)
            assert "## 一、" in md and "## 四、" in md and "## 五、" in md
