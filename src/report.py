"""L3 加分功能：正式《個資蒐集告知與隱私衝擊初篩意見書》產生器（Markdown／HTML）。

設計原則（遵循 CLAUDE.md §2、§10 與老師 §3.3 去識別化規定）：
- 0 次額外 LLM 呼叫，純確定性將 L0（或 L2 上傳）實測軌跡、182 項代碼查表結果、
  裁決工具驗證明細與（選填）L1 追問／補件對照套版產出正式初篩意見書。
- 同時輸出 `.md` 與可於瀏覽器直接列印存 PDF 的精排版 `.html`（存於 outputs/）。
"""

from __future__ import annotations

import html
import re
from datetime import datetime
from pathlib import Path

from .corpus import ROOT

PATH_LABELS = {
    "round1_agree": "第 1 輪即達成一致",
    "round2_agree": "經第 2 輪重查後達成一致",
    "escalated": "兩輪仍存分歧／觸發防逕行採信護欄，升級人工覆核",
    "adopt_side": "裁決依工具確認一方引用不實後採信另一方",
    "degraded": "流程異常降級輸出（保守轉人工覆核）",
}


def _collect_code_checks(result: dict) -> list[dict]:
    rows: list[dict] = []
    seen: set[tuple] = set()
    for step in result.get("trace", []):
        for c in step.get("code_checks") or []:
            key = (c.get("paragraph_id"), c.get("code"), c.get("stated_name"))
            if key not in seen:
                seen.add(key)
                rows.append(c)
    return rows


def _collect_tool_results(result: dict) -> list[dict]:
    rows: list[dict] = []
    for step in result.get("trace", []):
        if step.get("node") == "adjudicator_select":
            for r in step.get("tool_results") or []:
                rows.append({"round": step.get("round"), **r})
    return rows


def _build_recommendations(result: dict, code_checks: list[dict]) -> list[str]:
    recs: list[str] = []
    f = result["final"]
    bad_codes = [c for c in code_checks if not c.get("match")]
    if bad_codes:
        seen_c: set[str] = set()
        for c in bad_codes:
            code = str(c.get("code"))
            if code in seen_c:
                continue
            seen_c.add(code)
            sug = c.get("suggested_code")
            if sug:
                recs.append(
                    f"修正特定目的代碼 **`{code}`**（條款寫「{c.get('stated_name')}」，現行代碼表為「{c.get('official_name')}」）"
                    f"→ 建議改為現行法定代碼 **`{sug}`**（位於 `{c.get('paragraph_id', '')}`）。"
                )
            else:
                recs.append(
                    f"核對特定目的代碼 **`{code}`**（條款寫「{c.get('stated_name')}」），與現行 182 項法定代碼表不符（位於 `{c.get('paragraph_id', '')}`）。"
                )
    for d in f.get("verify_basis", {}).get("defects") or []:
        if "代碼" in d and bad_codes:
            continue
        recs.append(f"針對查核爭點「{d}」，建議法遵人員複核條款內容並補充明確告知或取得法定例外要件。")
    if not recs:
        if f["conclusion"] == "合規":
            recs.append("本份條款經三代理獨立查核未發現法定告知缺漏或代碼錯置，建議定期隨法規修訂複檢即可。")
        else:
            recs.append("建議由法遵或隱私權承辦人員依上述爭議段落與條號進行人工覆核。")
    return recs


def generate_report_md(
    result: dict,
    followup_qa: dict | None = None,
    patch_comparison: dict | None = None,
) -> str:
    """從 L0／L2 執行結果（可選併入 L1 問答與補件對照）產出正式 Markdown 初篩意見書。"""
    f = result["final"]
    code_checks = _collect_code_checks(result)
    tool_results = _collect_tool_results(result)
    verify_logs = result.get("retriever_logs", {}).get("verification_agent", [])
    calls = result.get("calls", {})
    now = result.get("run_at") or datetime.now().isoformat(timespec="seconds")

    lines = [
        "# 個資蒐集告知與隱私衝擊初篩意見書",
        "",
        "> **產生單位**：輔仁大學資管系「人工智慧代理人」第 3 組（領域 6 多代理合規初篩系統）",
        f"> **產生時間**：{now}",
        "",
        "---",
        "",
        "## 一、案件基本資訊與初篩結論",
        "",
        "| 項目 | 內容 |",
        "| --- | --- |",
        f"| 受測案例 | `{result.get('case', '')}`（來源：`{result.get('case_file', '')}`） |",
        f"| **初篩結論** | **{f['conclusion']}** |",
        f"| 信心值 | **{f['confidence']}** |",
        f"| 審查路徑 | `{f['path']}`（{PATH_LABELS.get(f['path'], f['path'])}，共 {f['rounds']} 輪） |",
        f"| 使用模型與耗時 | `{', '.join(result.get('models', []))}`（主呼叫 {calls.get('main', 0)} 次／重試 {calls.get('retries', 0)} 次，耗時 {result.get('seconds', 0)} 秒） |",
        f"| 綜合理由 | {f.get('reason', '')} |",
        "",
    ]

    if result.get("ingest"):
        ing = result["ingest"]
        fdesc = "、".join(
            f"`{x['filename']}`（{'多模態 OCR' if x['used_ocr'] else '純文字'}，{x['chars']} 字）"
            for x in ing.get("files", [])
        )
        lines += [
            f"- **L2 上傳與辨識來源**：{fdesc}；自動切段 `{', '.join(ing.get('chunk_ids', []))}`。",
            "",
        ]

    lines += [
        "## 二、法規依據與爭議段落",
        "",
        f"- **最終依據條號**：{'、'.join(f'`{a}`' for a in f.get('articles', [])) or '（無）'}",
        f"- **爭議／關聯段落**：{'、'.join(f'`{p}`' for p in f.get('disputed_paragraph_ids', [])) or '（無）'}",
        f"- **裁決代理依據條號**：{'、'.join(f'`{a}`' for a in f.get('adjudicator_basis_articles', [])) or '（無）'}",
        "",
        "## 三、三代理獨立查核稽核紀錄",
        "",
        "### 3.1 執行代理（初審｜語意檢索）",
        f"- **初審結論**：`{f['exec_basis'].get('conclusion')}`",
        f"- **引用條號**：{'、'.join(f'`{a}`' for a in f['exec_basis'].get('articles', [])) or '（無）'}",
        f"- **引用段落**：{'、'.join(f'`{p}`' for p in f['exec_basis'].get('paragraph_ids', [])) or '（無）'}",
        "",
        "### 3.2 查核代理（獨立複核｜BM25＋182 項代碼查表，不看執行原文）",
        f"- **查核判定**：`{f['verify_basis'].get('verdict')}`",
        f"- **認定條號**：{'、'.join(f'`{a}`' for a in f['verify_basis'].get('articles', [])) or '（無）'}",
        f"- **獨立取證段落 ID**：{'、'.join(f'`{e}`' for e in f['verify_basis'].get('evidence_ids', [])) or '（無）'}",
        "- **查核自產查詢原文**：",
    ]
    vq_steps = [s for s in result.get("trace", []) if s.get("node") == "verification_query" and s.get("queries")]
    if vq_steps:
        log_iter = iter(verify_logs)
        for s in vq_steps:
            tag = "第 1 輪（未見初審結論與條號，獨立自產）" if s.get("round") == 1 else f"第 {s.get('round')} 輪（依裁決爭點重查）"
            lines.append(f"  - **{tag}**：")
            for q in s["queries"]:
                lg = next(log_iter, {"query": q, "ids": []})
                lines.append(f"    - 「{lg['query']}」 → 取回 `{', '.join(lg.get('ids', [])[:5])}`")
    elif verify_logs:
        for log in verify_logs:
            lines.append(f"  - 「{log['query']}」 → 取回 `{', '.join(log.get('ids', [])[:5])}`")
    else:
        lines.append("  - （無紀錄）")

    defects = f["verify_basis"].get("defects") or []
    lines.append("- **查核指出爭點（defects）**：")
    if defects:
        for d in defects:
            lines.append(f"  - {d}")
    else:
        lines.append("  - （無爭點）")

    lines += [
        "",
        "### 3.3 裁決代理（工具驗證與路由決策｜只看代號不看原文）",
    ]
    if tool_results:
        lines += [
            "| 輪次 | 呼叫工具 | 查核對象 | 回傳結果（是／否） |",
            "| :---: | --- | --- | :---: |",
        ]
        for r in tool_results:
            res_str = "✅ True" if r.get("result") else "❌ False"
            lines.append(f"| 第 {r.get('round')} 輪 | `{r.get('tool')}` | `{r.get('arg')}` | {res_str} |")
    else:
        lines.append("- （本案無工具呼叫紀錄）")

    if result.get("overrides"):
        lines += ["", "- **安全護欄紀錄**：" + "；".join(result["overrides"])]

    lines += [
        "",
        "## 四、182 項特定目的代碼查表核對明細",
        "",
    ]
    if code_checks:
        bad_cnt = sum(1 for c in code_checks if not c.get("match"))
        lines += [
            f"共掃描 **{len(code_checks)} 筆**特定目的代碼（相符 **{len(code_checks) - bad_cnt} 筆**、不符 **{bad_cnt} 筆**）：",
            "",
            "| 段落 ID | 代碼 | 條款填寫名稱 | 現行法定名稱 | 核對結果 | 建議代碼 |",
            "| --- | :---: | --- | --- | :---: | :---: |",
        ]
        for c in code_checks:
            status = "✅ 相符" if c.get("match") else "❌ 不符"
            sug = f"`{c['suggested_code']}`" if c.get("suggested_code") else "—"
            lines.append(
                f"| `{c.get('paragraph_id', '')}` | `{c.get('code', '')}` | {c.get('stated_name', '')} | "
                f"{c.get('official_name') or '（不存在）'} | {status} | {sug} |"
            )
    else:
        lines.append("（本條款未出現三位數特定目的代碼。）")

    lines += [
        "",
        "## 五、具體修訂與補件建議",
        "",
    ]
    for i, rec in enumerate(_build_recommendations(result, code_checks), start=1):
        lines.append(f"{i}. {rec}")

    if followup_qa or patch_comparison:
        lines += ["", "## 六、L1 對話追問與補件重跑紀錄", ""]
        if followup_qa:
            lines += [
                f"### 6.1 追問：「{followup_qa.get('question', '')}」",
                "",
                followup_qa.get("answer", ""),
                "",
            ]
        if patch_comparison:
            b = patch_comparison.get("before")
            a = patch_comparison["after"]
            lines += ["### 6.2 補件前後對照（經完整 L0 三代理獨立重跑）", ""]
            if b:
                lines += [
                    "| 項目 | 補件前 | 補件後 |",
                    "| --- | --- | --- |",
                    f"| 初篩結論（信心值） | {b['conclusion']}（{b['confidence']}） | **{a['conclusion']}（{a['confidence']}）** |",
                    f"| 審查路徑／輪數 | `{b['path']}`（{b['rounds']} 輪） | `{a['path']}`（{a['rounds']} 輪） |",
                    f"| 代碼查表不符數 | {b['bad_code_count']} 筆（{', '.join(b['bad_codes']) or '無'}） | **{a['bad_code_count']} 筆（{', '.join(a['bad_codes']) or '無'}）** |",
                    f"| 依據條號 | {'、'.join(b['articles']) or '無'} | {'、'.join(a['articles']) or '無'} |",
                ]
            else:
                lines.append(f"- 補件後結論：**{a['conclusion']}**（信心值：{a['confidence']}，代碼不符：{a['bad_code_count']} 筆）")

    lines += [
        "",
        "---",
        "",
        "## 附註：初篩定位與人工覆核聲明",
        "",
        "本意見書由多代理個資合規初篩系統自動產出，定位為「**優先保留風險敏感度、將爭議與灰色地帶標記交由人工複審**」之輔助工具，"
        "不取代正式法律意見。凡標記為「需人工覆核」或「不合規」之案件，應由法遵人員依所列條號與段落進行最終認定。",
    ]
    return "\n".join(lines)


def _md_inline_to_html(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return s


def generate_report_html(md_text: str, title: str = "個資蒐集告知與隱私衝擊初篩意見書") -> str:
    """將 Markdown 意見書轉成可直接於瀏覽器列印存 PDF 的精排版 HTML（無額外相依套件）。"""
    body: list[str] = []
    in_ul, in_ol, in_table = False, False, False
    table_header_done = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            body.append("</ul>")
            in_ul = False
        if in_ol:
            body.append("</ol>")
            in_ol = False

    def close_table():
        nonlocal in_table, table_header_done
        if in_table:
            body.append("</tbody></table>")
            in_table = False
            table_header_done = False

    for raw in md_text.splitlines():
        ln = raw.strip()
        if not ln:
            close_lists()
            close_table()
            continue
        if ln == "---":
            close_lists()
            close_table()
            body.append("<hr>")
            continue
        if ln.startswith("|") and ln.endswith("|"):
            close_lists()
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            if not in_table:
                body.append("<table><thead><tr>" + "".join(f"<th>{_md_inline_to_html(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
                table_header_done = True
            else:
                body.append("<tr>" + "".join(f"<td>{_md_inline_to_html(c)}</td>" for c in cells) + "</tr>")
            continue
        close_table()
        if ln.startswith("### "):
            close_lists()
            body.append(f"<h3>{_md_inline_to_html(ln[4:])}</h3>")
        elif ln.startswith("## "):
            close_lists()
            body.append(f"<h2>{_md_inline_to_html(ln[3:])}</h2>")
        elif ln.startswith("# "):
            close_lists()
            body.append(f"<h1>{_md_inline_to_html(ln[2:])}</h1>")
        elif ln.startswith("> "):
            close_lists()
            body.append(f"<blockquote>{_md_inline_to_html(ln[2:])}</blockquote>")
        elif re.match(r"^\d+\.\s+", ln):
            if in_ul:
                body.append("</ul>")
                in_ul = False
            if not in_ol:
                body.append("<ol>")
                in_ol = True
            body.append(f"<li>{_md_inline_to_html(re.sub(r'^\\d+\\.\\s+', '', ln))}</li>")
        elif ln.startswith("- "):
            if in_ol:
                body.append("</ol>")
                in_ol = False
            if not in_ul:
                body.append("<ul>")
                in_ul = True
            body.append(f"<li>{_md_inline_to_html(ln[2:])}</li>")
        else:
            close_lists()
            body.append(f"<p>{_md_inline_to_html(ln)}</p>")

    close_lists()
    close_table()

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: "Microsoft JhengHei", "Noto Sans TC", sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1.5rem; color: #1f2937; line-height: 1.7; }}
  h1 {{ font-size: 1.7rem; border-bottom: 3px solid #1d4ed8; padding-bottom: 0.4rem; color: #1e3a8a; }}
  h2 {{ font-size: 1.25rem; margin-top: 1.6rem; color: #1e40af; border-left: 4px solid #3b82f6; padding-left: 0.6rem; }}
  h3 {{ font-size: 1.05rem; margin-top: 1.1rem; color: #374151; }}
  blockquote {{ background: #eff6ff; border-left: 4px solid #2563eb; margin: 0.5rem 0; padding: 0.5rem 0.9rem; color: #1e3a8a; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.8rem 0; font-size: 0.92rem; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 0.45rem 0.65rem; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  code {{ background: #f1f5f9; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.88em; }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 1.4rem 0; }}
  @media print {{ body {{ margin: 0; max-width: 100%; }} }}
</style>
</head>
<body>
{"".join(body)}
</body>
</html>"""


def save_report(
    result: dict,
    out_dir: str | Path | None = None,
    followup_qa: dict | None = None,
    patch_comparison: dict | None = None,
) -> dict:
    """產出並儲存 .md 與 .html 兩份正式初篩意見書。"""
    md_text = generate_report_md(result, followup_qa=followup_qa, patch_comparison=patch_comparison)
    html_text = generate_report_html(md_text, title=f"個資初篩意見書｜{result.get('case', '')}")
    target_dir = Path(out_dir) if out_dir else (ROOT / "outputs")
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"report_{result.get('case', 'case')}_{result.get('backend', 'run')}"
    md_path = target_dir / f"{stem}.md"
    html_path = target_dir / f"{stem}.html"
    md_path.write_text(md_text, encoding="utf-8")
    html_path.write_text(html_text, encoding="utf-8")
    return {
        "markdown": md_text,
        "md_path": str(md_path.relative_to(ROOT)) if md_path.is_relative_to(ROOT) else str(md_path),
        "html_path": str(html_path.relative_to(ROOT)) if html_path.is_relative_to(ROOT) else str(html_path),
    }
