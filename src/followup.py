"""L1 加分功能：對話追問（「為什麼不行？」「補件後呢？」）。

設計原則（遵循 CLAUDE.md §2、§3.1、§10）：
- 不動 L0 核心程式（agents.py、graph.py、tools.py 等），不新增第 4 個代理。
- ask_why()：根據剛跑完的 L0 軌跡回答追問（1 次 LLM 呼叫；出錯時改回確定性軌跡摘要，不中斷）。
- apply_patch()：在記憶體中建立修補後的 Corpus 副本，絕不寫入 data/ 唯讀語料，
  同時確保語意檢索、BM25、182 項代碼查表與裁決 check_quote 都能讀到修補後內容。
- rerun_with_patch()：用修補後語料完整重跑 L0 三代理獨立查核，輸出「補件前 vs. 補件後」對照。
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import replace
from pathlib import Path

from .corpus import CaseDoc, Chunk, Corpus, ROOT, load_corpus, resolve_case
from .llm import Backend, LLMError, extract_json, get_backend

# ---------------------------------------------------------------------------
# 內建展示用補件範本（對應期中 §7 情境一、情境二）
# ---------------------------------------------------------------------------

PATCH_PRESETS: dict[str, dict] = {
    "D_fix_codes": {
        "case": "D",
        "label": "文件 D 補件：將 5 個錯置的特定目的代碼修正為現行法定代碼（088→090、147→148、150→152、173→181、176→069）",
        "patches": [
            {"op": "replace_text", "paragraph_id": None, "old": "○八八 消費者、客戶管理與服務", "new": "○九○ 消費者、客戶管理與服務"},
            {"op": "replace_text", "paragraph_id": None, "old": "一四七 網路購物及其他電子商務服務", "new": "一四八 網路購物及其他電子商務服務"},
            {"op": "replace_text", "paragraph_id": None, "old": "一五○ 廣告和商業行為管理業務", "new": "一五二 廣告和商業行為管理業務"},
            {"op": "replace_text", "paragraph_id": None, "old": "一七三 其他經營合於營業登記項目或組織章程所定之業務", "new": "一八一 其他經營合於營業登記項目或組織章程所定之業務"},
            {"op": "replace_text", "paragraph_id": None, "old": "一七六 其他契約、類似契約或法律關係管理之事務或業務", "new": "○六九 其他契約、類似契約或法律關係管理之事務或業務"},
        ],
    },
    "B_add_category": {
        "case": "B",
        "label": "文件 B 補件（只補類別欄）：於 §2 個資類別欄補列步行、運動、睡眠等健康活動紀錄（測試灰色地帶是否仍謹慎覆核）",
        "patches": [
            {
                "op": "append_to_paragraph",
                "paragraph_id": "文件B-告知-§2",
                "text": "\n（補件增列）健康減碳數據服務相關資料：Apple Health、Google Health Connect 之步行、運動、睡眠等歷史活動紀錄。",
            }
        ],
    },
    "B_remove_health": {
        "case": "B",
        "label": "文件 B 補件（移除健康資料蒐集）：將 §1.2 健康減碳數據服務改為僅蒐集搭乘紀錄，不再蒐集步行、運動、睡眠資料",
        "patches": [
            {
                "op": "replace_text",
                "paragraph_id": "文件B-告知-§1.2",
                "old": "Apple Health、Google Health Connect 的步行、運動、睡眠等歷史資料、",
                "new": "",
            },
            {
                "op": "replace_text",
                "paragraph_id": "文件B-告知-§1.2",
                "old": "統計健康數據、走路及騎乘之距離及步數",
                "new": "統計搭乘大眾運具次數與減碳里程",
            },
        ],
    },
    "U_fix_codes": {
        "case": "文件U-上傳",
        "label": "L2 上傳截圖補件：將截圖中 2 個錯置代碼修正為現行法定代碼（088→090、147→148）",
        "patches": [
            {"op": "replace_text", "paragraph_id": None, "old": "○八八 消費者、客戶管理與服務", "new": "○九○ 消費者、客戶管理與服務"},
            {"op": "replace_text", "paragraph_id": None, "old": "一四七 網路購物及其他電子商務服務", "new": "一四八 網路購物及其他電子商務服務"},
        ],
    },
}


# ---------------------------------------------------------------------------
# 記憶體內條款修補（不動磁碟 data/ 唯讀語料）
# ---------------------------------------------------------------------------

def apply_patch(corpus: Corpus, case_key: str, patches: list[dict]) -> Corpus:
    """建立修補後的 Corpus 淺拷貝：只替換目標 CaseDoc 的 chunks，不修改原物件與磁碟檔案。"""
    if case_key not in corpus.cases:
        raise KeyError(f"找不到受測條款：{case_key}")
    orig_doc = corpus.cases[case_key]
    new_chunks = [copy.copy(c) for c in orig_doc.chunks]

    for p in patches:
        op = p.get("op")
        pid = p.get("paragraph_id")
        if op == "replace_text":
            old, new = str(p.get("old", "")), str(p.get("new", ""))
            if not old:
                continue
            for ch in new_chunks:
                if pid is None or ch.id == pid:
                    ch.text = ch.text.replace(old, new)
        elif op == "append_to_paragraph":
            text = str(p.get("text", ""))
            matched = False
            for ch in new_chunks:
                if ch.id == pid:
                    ch.text = (ch.text + "\n" + text).strip()
                    matched = True
            if not matched:
                raise KeyError(f"補件目標段落不存在：{pid}")
        elif op == "add_chunk":
            cid = str(p.get("paragraph_id") or f"{case_key}-補件")
            title = str(p.get("title") or "補件補充條款")
            text = str(p.get("text") or "").strip()
            new_chunks.append(Chunk(id=cid, kind="case", source=orig_doc.path.name, title=title, text=text))
        else:
            raise ValueError(f"不支援的補件操作：{op}")

    new_doc = CaseDoc(
        key=orig_doc.key,
        letter=orig_doc.letter,
        path=orig_doc.path,
        role=orig_doc.role,
        title=orig_doc.title,
        chunks=new_chunks,
    )
    new_cases = dict(corpus.cases)
    new_cases[case_key] = new_doc
    return replace(corpus, cases=new_cases)


# ---------------------------------------------------------------------------
# L1-A：「為什麼不行？」（嚴格基於軌跡的對話追問）
# ---------------------------------------------------------------------------

def _extract_bad_codes(result: dict) -> list[dict]:
    bad: list[dict] = []
    seen: set[tuple] = set()
    for step in result.get("trace", []):
        for c in step.get("code_checks") or []:
            if not c.get("match"):
                key = (c.get("paragraph_id"), c.get("code"), c.get("stated_name"))
                if key not in seen:
                    seen.add(key)
                    bad.append({
                        "paragraph_id": c.get("paragraph_id"),
                        "code": c.get("code"),
                        "stated_name": c.get("stated_name"),
                        "official_name": c.get("official_name"),
                        "suggested_code": c.get("suggested_code"),
                    })
    return bad


def _extract_tool_results(result: dict) -> list[dict]:
    out: list[dict] = []
    for step in result.get("trace", []):
        if step.get("node") == "adjudicator_select":
            for r in step.get("tool_results") or []:
                out.append({"round": step.get("round"), **r})
    return out


def _deterministic_why(result: dict, question: str) -> str:
    """後端失敗時的降級回覆：直接由軌跡欄位組裝，保證現場不中斷。"""
    f = result["final"]
    bad_codes = _extract_bad_codes(result)
    lines = [
        f"【軌跡摘要回覆（對應問題：{question}）】",
        f"- 結論：{f['conclusion']}（信心值：{f['confidence']}，路徑：{f['path']}，共 {f['rounds']} 輪）",
        f"- 依據條號：{'、'.join(f['articles']) or '（無）'}",
        f"- 爭議段落：{'、'.join(f['disputed_paragraph_ids']) or '（無）'}",
        f"- 執行代理看法：{f['exec_basis']['conclusion']}（{'、'.join(f['exec_basis']['articles']) or '無'}）",
        f"- 查核代理看法：{f['verify_basis']['verdict']}（{'、'.join(f['verify_basis']['articles']) or '無'}）",
    ]
    if f["verify_basis"].get("defects"):
        lines.append("- 查核指出的爭點：" + "；".join(f["verify_basis"]["defects"]))
    if bad_codes:
        items = [f"{c['code']}「{c['stated_name']}」（法定為「{c['official_name']}」，建議改用 {c['suggested_code']}）"
                 for c in bad_codes]
        lines.append("- 代碼查表不符明細：" + "；".join(items))
    lines.append(f"- 裁決理由：{f['reason']}")
    return "\n".join(lines)


def build_why_prompt(result: dict, question: str, corpus: Corpus | None = None) -> str:
    f = result["final"]
    bad_codes = _extract_bad_codes(result)
    tools = _extract_tool_results(result)
    verify_queries = [log["query"] for log in result.get("retriever_logs", {}).get("verification_agent", [])]

    law_notes: list[str] = []
    if corpus is not None:
        seen_art: set[str] = set()
        for ref in f.get("articles", []):
            base = ref.split("-")[0] + "-" + ref.split("-")[1] if ref.count("-") >= 1 else ref
            if base in corpus.articles and base not in seen_art:
                seen_art.add(base)
                law_notes.append(f"[{base}] {corpus.articles[base].text[:240]}")

    payload = {
        "case": result.get("case"),
        "final": f,
        "verify_queries": verify_queries,
        "bad_codes": bad_codes,
        "adjudicator_tool_results": tools,
    }
    law_block = ("\n【相關法條參考】\n" + "\n".join(law_notes)) if law_notes else ""
    return (
        "請使用繁體中文，以簡潔、白話且有條理的方式回答使用者的追問。\n"
        "【嚴格規則】\n"
        "1. 只能根據下方「系統軌跡資料」回答，不可捏造軌跡中沒出現的條號、段落 ID 或事實。\n"
        "2. 回答請分三點：① 為什麼得出這個結論（指出具體段落 ID 與法規條號）；"
        "② 執行代理、查核代理與裁決代理各自看到／查到什麼；③ 具體應該怎麼補件或修改。\n"
        '3. 請輸出單一 JSON 物件：{"answer": "你的三點說明（200～350 字）"}。\n\n'
        f"【系統軌跡資料】\n{json.dumps(payload, ensure_ascii=False, indent=1)}"
        f"{law_block}\n\n"
        f"【使用者追問】\n{question}"
    )


def ask_why(result: dict, question: str, backend: Backend | str, corpus: Corpus | None = None) -> dict:
    """L1-A：根據剛跑完的 L0 軌跡回答「為什麼不行？」等追問（最多 1 次 LLM 呼叫）。"""
    be = backend if isinstance(backend, Backend) else get_backend(backend)
    prompt = build_why_prompt(result, question, corpus=corpus)
    t0 = time.time()
    degraded = False
    try:
        raw = (be.generate(prompt, "followup_why") or "").strip()
        if not raw:
            raise LLMError("模型回傳空內容")
        parsed = extract_json(raw)
        if isinstance(parsed, dict) and (parsed.get("answer") or parsed.get("response")):
            ans = str(parsed.get("answer") or parsed.get("response")).strip()
        else:
            ans = raw
    except Exception:
        ans = _deterministic_why(result, question)
        degraded = True

    f = result["final"]
    return {
        "case": result.get("case"),
        "question": question,
        "answer": ans,
        "degraded": degraded,
        "seconds": round(time.time() - t0, 2),
        "cited_articles": f.get("articles", []),
        "cited_paragraphs": f.get("disputed_paragraph_ids", []),
    }


# ---------------------------------------------------------------------------
# L1-B：「補件後呢？」（修補條款 → 完整重跑 L0 三代理獨立查核 → 前後對照）
# ---------------------------------------------------------------------------

def compare_before_after(before: dict | None, after: dict) -> dict:
    """整理補件前與補件後的結構化對照。"""
    af = after["final"]
    after_bad = _extract_bad_codes(after)
    after_tools = _extract_tool_results(after)
    after_queries = [log["query"] for log in after.get("retriever_logs", {}).get("verification_agent", [])]

    comp = {
        "case": after.get("case"),
        "before": None,
        "after": {
            "conclusion": af["conclusion"],
            "confidence": af["confidence"],
            "path": af["path"],
            "rounds": af["rounds"],
            "articles": af["articles"],
            "disputed_paragraph_ids": af["disputed_paragraph_ids"],
            "bad_code_count": len(after_bad),
            "bad_codes": sorted({c["code"] for c in after_bad}),
            "verify_queries": after_queries,
            "adjudicator_tool_count": len(after_tools),
            "reason": af["reason"],
        },
        "changed": {},
    }
    if before is not None:
        bf = before["final"]
        before_bad = _extract_bad_codes(before)
        comp["before"] = {
            "conclusion": bf["conclusion"],
            "confidence": bf["confidence"],
            "path": bf["path"],
            "rounds": bf["rounds"],
            "articles": bf["articles"],
            "disputed_paragraph_ids": bf["disputed_paragraph_ids"],
            "bad_code_count": len(before_bad),
            "bad_codes": sorted({c["code"] for c in before_bad}),
            "reason": bf["reason"],
        }
        comp["changed"] = {
            "conclusion_changed": bf["conclusion"] != af["conclusion"],
            "bad_code_delta": len(after_bad) - len(before_bad),
            "resolved_codes": sorted(set(comp["before"]["bad_codes"]) - set(comp["after"]["bad_codes"])),
        }
    return comp


def format_comparison(comp: dict) -> str:
    """將補件前後對照整理成人類易讀的摘要文字。"""
    a = comp["after"]
    b = comp.get("before")
    lines = [f"=== L1 補件重跑結果對照（{comp['case']}）==="]
    if b:
        lines += [
            f"結論：{b['conclusion']}（信心值：{b['confidence']}）  →  {a['conclusion']}（信心值：{a['confidence']}）",
            f"路徑／輪數：{b['path']}（{b['rounds']} 輪）  →  {a['path']}（{a['rounds']} 輪）",
            f"依據條號：{'、'.join(b['articles']) or '無'}  →  {'、'.join(a['articles']) or '無'}",
            f"代碼查表不符數：{b['bad_code_count']} 筆（{b['bad_codes']}）  →  {a['bad_code_count']} 筆（{a['bad_codes']}）",
        ]
        if comp["changed"].get("resolved_codes"):
            lines.append(f"已解決的錯置代碼：{'、'.join(comp['changed']['resolved_codes'])}")
    else:
        lines += [
            f"補件後結論：{a['conclusion']}（信心值：{a['confidence']}，路徑：{a['path']}，{a['rounds']} 輪）",
            f"依據條號：{'、'.join(a['articles']) or '無'}",
            f"代碼查表不符數：{a['bad_code_count']} 筆（{a['bad_codes']}）",
        ]
    lines += [
        f"補件後查核自產查詢：{a['verify_queries']}",
        f"補件後裁決工具呼叫：{a['adjudicator_tool_count']} 次",
        f"補件後理由：{a['reason']}",
    ]
    return "\n".join(lines)


def rerun_with_patch(
    case: str,
    patches: list[dict],
    backend: Backend | str,
    prev_result: dict | None = None,
    corpus: Corpus | None = None,
    exec_retriever: str = "semantic",
    save: bool = True,
) -> dict:
    """L1-B：套用補件後完整重跑 L0 三代理流程，不修改原始語料與原 L0 軌跡檔。"""
    from .graph import OUTPUT_DIR, make_ctx, run_case  # 延後載入：僅重跑時需要 langgraph

    base_corpus = corpus or load_corpus()
    if case == "文件U-上傳" and "文件U-上傳" not in base_corpus.cases:
        from .ingest import DEMO_SCREENSHOT_TEXT, build_uploaded_corpus
        base_corpus = build_uploaded_corpus(base_corpus, DEMO_SCREENSHOT_TEXT, source_name="demo_upload_notice.png")
    doc = resolve_case(case, base_corpus.cases)
    patched_corpus = apply_patch(base_corpus, doc.key, patches)

    ctx = make_ctx(doc.key, backend, corpus=patched_corpus, exec_retriever=exec_retriever)
    if prev_result is None:
        candidates = [OUTPUT_DIR / f"trace_{doc.key}_{ctx.backend.name}.json"]
        if ctx.backend.name == "gemini":
            candidates.append(ROOT / "examples" / f"trace_文件{doc.letter}.json")
        for cand in candidates:
            if cand.exists():
                try:
                    prev_result = json.loads(cand.read_text(encoding="utf-8"))
                    break
                except Exception:
                    prev_result = None
    patched_result = run_case(ctx, save=False)

    trace_file = None
    if save:
        name = f"trace_{doc.key}_patched_{ctx.backend.name}.json"
        text = json.dumps(patched_result, ensure_ascii=False, indent=2)
        for out_dir in (OUTPUT_DIR, Path.cwd() / "outputs_local"):
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / name
                path.write_text(text, encoding="utf-8")
                trace_file = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                break
            except OSError:
                continue
        patched_result["trace_file"] = trace_file

    comparison = compare_before_after(prev_result, patched_result)
    return {
        "patches": patches,
        "patched_result": patched_result,
        "comparison": comparison,
        "summary": format_comparison(comparison),
        "trace_file": trace_file,
    }
