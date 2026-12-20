"""測試 W13 洞 ③ Token 記錄、第六節自動執行紀錄匯出與現場證據 ID 原文快查。"""

import json
from pathlib import Path

from src.corpus import ROOT, load_corpus
from src.execution_log import (
    export_execution_log_md,
    export_sequence_svg,
    lookup_evidence_text,
    save_execution_log_md,
    save_sequence_svg,
)
from src.llm import MockBackend


def test_backend_usage_summary_records_tokens():
    be = MockBackend({"execution_agent": [{"ok": True}]})
    be.generate("p1", "execution_agent")
    be.history[0]["usage"] = {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}
    u = be.usage_summary()
    assert u == {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150}


def test_export_execution_log_md_on_real_trace_d():
    trace_path = ROOT / "examples" / "trace_文件D.json"
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    md = export_execution_log_md(data)
    # 必須清楚區分代理與程式，且涵蓋第六節四件事
    assert "〔執行代理｜" in md
    assert "〔查核代理｜第 1 段：自產查詢原文" in md
    assert "〔查核代理｜第 2 段：獨立比對判定〕" in md
    assert "〔裁決代理｜第 1 段：自主選擇查核工具" in md
    assert "〔裁決代理｜第 2 段：判斷與路由決策〕" in md
    assert "〔程式｜流程控制〕" in md
    assert "〔程式｜流程結案〕" in md
    assert "## 第 1 輪" in md and "## 第 2 輪" in md and "## 最終結論" in md
    assert "33,336" in md  # 新版黃金軌跡包含真實 Token 數


def test_export_execution_log_md_legacy_without_tokens():
    trace_path = ROOT / "examples" / "trace_文件D.json"
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    data.pop("tokens", None)
    md = export_execution_log_md(data)
    assert "未記錄（舊版軌跡）" in md  # 舊版無 Token 欄位不補造


def test_export_execution_log_md_with_tokens_and_save(tmp_path: Path):
    trace_path = ROOT / "examples" / "trace_文件D.json"
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    data["tokens"] = {"input_tokens": 8000, "output_tokens": 1200, "total_tokens": 9200}
    out = save_execution_log_md(data, out_dir=tmp_path, filename="執行紀錄_第3組_測試.md")
    saved = (tmp_path / "執行紀錄_第3組_測試.md").read_text(encoding="utf-8")
    assert "9,200" in saved and out.endswith("執行紀錄_第3組_測試.md")


def test_lookup_evidence_text_resolves_case_law_and_code():
    corpus = load_corpus()
    t_case = lookup_evidence_text("文件D-隱私-§2", corpus)
    assert "文件D-隱私-§2" in t_case and "蒐集" in t_case

    t_law = lookup_evidence_text("個資法-第8條-1-2", corpus)
    assert "個資法-第8條-1-2" in t_law and "蒐集之目的" in t_law

    t_code = lookup_evidence_text("特定目的-088", corpus)
    assert "特定目的-088" in t_code and "核貸" in t_code

    # 支援直接貼純三碼、國字碼、C 類碼、引文代號 Q1，以及帶反引號／括號之複製字串
    assert "核貸" in lookup_evidence_text("088", corpus)
    assert "核貸" in lookup_evidence_text("`088`", corpus)
    assert "文件D-隱私-§2" in lookup_evidence_text("「`文件D-隱私-§2`」、", corpus)
    assert "核貸" in lookup_evidence_text("○八八", corpus)
    assert "C001" in lookup_evidence_text("C001", corpus)
    q_txt = lookup_evidence_text("Q1", corpus, result={"quotebook": {"Q1": {"paragraph_id": "文件D-隱私-§2", "text": "蒐集主體"}}})
    assert "Q1" in q_txt and "文件D-隱私-§2" in q_txt

    t_miss = lookup_evidence_text("不存在的ID-999", corpus)
    assert "找不到證據 ID" in t_miss


def test_export_sequence_svg_on_real_trace_d(tmp_path: Path):
    trace_path = ROOT / "examples" / "trace_文件D.json"
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    svg = export_sequence_svg(data)
    assert svg.startswith("<svg") and "執行代理" in svg and "查核代理" in svg and "裁決代理" in svg
    assert "第 1 輪" in svg and "第 2 輪" in svg and "最終結論" in svg
    out = save_sequence_svg(data, out_dir=tmp_path, filename="test_seq.svg")
    assert (tmp_path / "test_seq.svg").exists() and out.endswith("test_seq.svg")
