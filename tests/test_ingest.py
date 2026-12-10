"""L2 文件上傳與多模態影像辨識單元測試（使用假 ocr_fn 與 mock 後端，0 額度消耗）。"""

from __future__ import annotations

from src.corpus import load_corpus
from src.followup import ask_why
from src.ingest import (
    CASE_KEY,
    DEMO_SCREENSHOT_TEXT,
    build_uploaded_corpus,
    extract_text_from_file,
    run_uploaded_files,
    sanitize_pii,
    segment_raw_text,
)
from src.llm import MockBackend
from src.retrievers import BM25Retriever
from src.tools import QuoteBook, check_case_codes


def test_sanitize_pii_masks_sensitive_data_without_touching_codes():
    raw = (
        "聯絡人王小明 0912-345-678，身分證 A123456789，信箱 test.user@example.com；"
        "特定目的代碼 ○八八、147、040，個資類別 C001。"
    )
    clean = sanitize_pii(raw)
    assert "0912-345-678" not in clean
    assert "A123456789" not in clean
    assert "test.user@example.com" not in clean
    assert "〔已遮蔽電話〕" in clean
    assert "〔已遮蔽身分證號〕" in clean
    assert "〔已遮蔽信箱〕" in clean
    # 三位數法定代碼與 C001 不得被誤傷
    assert "○八八" in clean and "147" in clean and "040" in clean and "C001" in clean


def test_segment_raw_text_and_l0_compatibility():
    corpus = load_corpus()
    uploaded = build_uploaded_corpus(corpus, DEMO_SCREENSHOT_TEXT, source_name="demo.png")
    doc = uploaded.cases[CASE_KEY]

    # 所有段落 ID 必須以「文件」開頭，才能相容 L0 檢索器與 finalize
    assert len(doc.chunks) >= 4
    assert all(ch.id.startswith("文件") for ch in doc.chunks)

    # 182 項代碼查表必須從上傳條款抓出 088、147 錯置，135 相符
    checks = [r for ch in doc.chunks for r in check_case_codes(ch.text, uploaded)]
    bad_codes = {r["code"] for r in checks if not r["match"]}
    ok_codes = {r["code"] for r in checks if r["match"]}
    assert {"088", "147"}.issubset(bad_codes)
    assert "135" in ok_codes

    # BM25 分開取段（k_case=3）能撈出上傳段落
    bm25 = BM25Retriever(uploaded, CASE_KEY)
    hits = bm25.search("特定目的 網路購物", k=2, k_case=3)
    assert any(h.id.startswith(CASE_KEY) for h in hits)

    # 裁決 check_quote 能驗證上傳段落裡的真實引文
    qb = QuoteBook()
    sec2 = next(ch for ch in doc.chunks if "一四七" in ch.text)
    qid = qb.add(sec2.id, "一四七 網路購物及其他電子商務服務")
    assert qb.check_quote(qid, uploaded) is True
    assert CASE_KEY not in corpus.cases  # 原 corpus 不被污染


def test_extract_text_from_file_dispatches_text_and_image():
    # 純文字檔不呼叫 ocr_fn
    called = []
    txt_res = extract_text_from_file(
        "一、蒐集目的\n040 行銷".encode("utf-8"),
        filename="notice.txt",
        ocr_fn=lambda b, m: called.append((b, m)) or "should not run",
    )
    assert txt_res["used_ocr"] is False
    assert called == []
    assert "040 行銷" in txt_res["text"]

    # PNG 圖片必須呼叫 ocr_fn
    img_res = extract_text_from_file(
        b"\x89PNG\r\nfake",
        filename="capture.png",
        ocr_fn=lambda b, m: called.append(m) or DEMO_SCREENSHOT_TEXT,
    )
    assert img_res["used_ocr"] is True
    assert called == ["image/png"]
    assert "一四七" in img_res["text"]


def test_run_uploaded_files_end_to_end_and_chains_to_l1():
    script = {
        "execution_agent": [{
            "reasoning": "上傳條款六事項齊備，暫判合規。",
            "conclusion": "合規",
            "articles": ["個資法第8條第1項"],
            "quotes": [{"paragraph_id": f"{CASE_KEY}-§2", "text": "蒐集主體：〔測試公司〕"}],
            "reason": "初審見六事項標題齊備判合規。",
        }],
        "verification_query": [{
            "reasoning": "獨立查核特定目的代碼與告知事項。",
            "queries": ["特定目的代碼表", "個人資料之類別列出項目", "利用期間地區對象方式"],
        }],
        "verification_judge": [{
            "reasoning": "代碼查表抓到 088、147 與代碼表不符，屬蒐集之目的未明確載明。",
            "verdict": "不成立",
            "basis_found": True,
            "basis_supports": False,
            "basis_comment": "代碼 088、147 錯置，初審合規不成立。",
            "evidence_ids": [f"{CASE_KEY}-§3"],
            "defects": ["代碼 088、147 與代碼表不符"],
            "articles": ["個資法第8條第1項第2款"],
            "reason": "代碼錯置，違反第8條第1項第2款。",
        }],
        "adjudicator_select": [{
            "reasoning": "查核雙方條號與引文 Q1。",
            "check_article": ["個資法-第8條-1-2"],
            "check_quote": ["Q1"],
        }],
        "adjudicator_decide": [{
            "reasoning": "第 1 輪雙方分歧實質，先退回雙方重查。",
            "consistent": False,
            "substantive": True,
            "stronger_side": "verification_agent",
            "next": "both",
            "questions": [{"to": "both", "question": "請重查代碼 088 與 147 是否與現行代碼表相符", "articles": ["個資法第8條第1項第2款"]}],
            "basis_articles": ["個資法-第8條-1-2"],
            "final": None,
            "reason": "分歧實質，退回第 2 輪重查。",
        }],
        "followup_why": ["截圖中文件U-上傳-§3 將網購標成 147、客戶管理標成 088，建議分別修正為 148 與 090。"],
    }
    # 第 2 輪 verification_query 用新查詢避免重複驗證失敗
    script["verification_query"].append({
        "reasoning": "第 2 輪依爭點改寫新查詢。",
        "queries": ["網購特定目的法定代碼", "消費者客戶管理法定代碼", "當事人權利行使方式"],
    })

    be = MockBackend(script)
    out = run_uploaded_files(
        [("demo_capture.png", b"\x89PNGfake")],
        backend=be,
        exec_retriever="bm25",
        ocr_fn=lambda b, m: DEMO_SCREENSHOT_TEXT,
        save=False,
    )
    res = out["result"]
    assert res["case"] == CASE_KEY
    assert res["ingest"]["files"][0]["used_ocr"] is True
    assert res["final"]["conclusion"] == "需人工覆核"
    assert res["final"]["path"] == "escalated"

    # 無縫銜接 L1 ask_why()
    why = ask_why(res, "為什麼這張截圖有問題？", be, corpus=out["ctx"].corpus)
    assert why["degraded"] is False
    assert "147" in why["answer"]
