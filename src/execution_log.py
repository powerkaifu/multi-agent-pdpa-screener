"""自動產出老師《期末報告說明》第六節要求之執行紀錄（Markdown）與現場證據原文快查。

設計原則：
- 100% 由程式從真實執行結果（JSON 軌跡）自動轉換，絕不手寫或補造欄位。
- 每一步皆明確標示 actor（執行代理／查核代理／裁決代理／程式〔檢索／工具／流程控制〕），
  清楚區分代理判斷與程式控制。
- 完整呈現第六節 4 件事：① 查核代理自產查詢原文與取回證據 ID；② 查核代理同意或不同意與理由；
  ③ 退回重做第 2 輪內容；④ 最終結論、依據、信心值與成本統計（呼叫次數、秒數、Token）。
"""

from __future__ import annotations

from pathlib import Path

from .corpus import Corpus, ROOT, normalize_article_ref, split_article_ref


def _fmt_tokens(tokens: dict | None) -> str:
    if not tokens or tokens.get("total_tokens") is None:
        return "未記錄（舊版軌跡）"
    return (
        f"輸入 {tokens['input_tokens']:,} ／ 輸出 {tokens['output_tokens']:,} ／ "
        f"合計 **{tokens['total_tokens']:,}** tokens"
    )


def _match_llm_call(llm_calls: list[dict], cursor: dict[str, int], role: str) -> dict | None:
    """依序取回該角色對應的最後一次成功（或對應）LLM 呼叫成本紀錄。"""
    idx = cursor.get(role, 0)
    matched = None
    for i in range(idx, len(llm_calls)):
        if llm_calls[i].get("role") == role:
            matched = llm_calls[i]
            cursor[role] = i + 1
            break
    return matched


def _cost_tag(call_rec: dict | None) -> str:
    if not call_rec:
        return ""
    parts = [f"{call_rec.get('seconds', 0)} 秒"]
    u = call_rec.get("usage")
    if u and u.get("total_tokens") is not None:
        parts.append(f"{u['total_tokens']:,} tokens（入 {u['input_tokens']:,}／出 {u['output_tokens']:,}）")
    return f"（{'，'.join(parts)}）"


def export_execution_log_md(result: dict) -> str:
    """由執行結果 dict 自動轉成可讀、可逐行對照第六節 4 要件的 Markdown 執行紀錄。"""
    f = result["final"]
    calls = result.get("calls", {})
    tokens = result.get("tokens")
    llm_calls = result.get("llm_calls", [])
    verify_logs = result.get("retriever_logs", {}).get("verification_agent", [])
    vlog_idx = 0
    role_cursor: dict[str, int] = {}

    lines = [
        f"# 執行紀錄｜第 3 組（{result.get('case', '')}）",
        "",
        "> 本文件由 `src/execution_log.py` 自程式執行結果自動產生，非人工撰寫。",
        "",
        "## 基本資訊與成本統計（對應 W13 洞 ③）",
        "",
        "| 項目 | 內容 |",
        "| --- | --- |",
        f"| 測試案例 | `{result.get('case', '')}`（檔案：`{result.get('case_file', '')}`） |",
        f"| 執行時間 | `{result.get('run_at', '')}` |",
        f"| 模型與後端 | `{', '.join(result.get('models', []))}`（後端：`{result.get('backend', '')}`） |",
        "| 退回與終止規則（洞 ①） | 裁決代理依工具驗證結果動態決定 `next`；程式硬性上限 **最多 2 輪**、單題呼叫上限 **16 次**；無工具確認不實不得逕行採信單方 |",
        "| 共用格式與防錯（洞 ②′） | 五節點強制嚴格 JSON Schema 驗證＋最多重試 2 次；連續異常自動走 `degraded` 降級輸出 |",
        f"| 呼叫次數與耗時（洞 ③） | 主呼叫 **{calls.get('main', 0)} 次**／重試 **{calls.get('retries', 0)} 次**（共 {calls.get('total', 0)} 次），總耗時 **{result.get('seconds', 0)} 秒** |",
        f"| Token 用量（洞 ③） | {_fmt_tokens(tokens)} |",
        "",
        "---",
        "",
    ]

    seq = 0
    current_round = None

    for step in result.get("trace", []):
        node = step.get("node")
        rnd = step.get("round")

        if node == "finalize":
            lines += ["", "## 最終結論（對應第六節第 4 項）", ""]
            seq += 1
            lines += [
                f"{seq}. **〔程式｜流程結案〕**",
                f"   - **最終結論**：**{f['conclusion']}**",
                f"   - **信心值**：**{f['confidence']}**（依審查路徑 `{f['path']}` 由程式決定，共 {f['rounds']} 輪）",
                f"   - **最終依據條號**：{'、'.join(f'`{a}`' for a in f.get('articles', [])) or '（無）'}",
                f"   - **爭議段落 ID**：{'、'.join(f'`{p}`' for p in f.get('disputed_paragraph_ids', [])) or '（無）'}",
                f"   - **執行代理依據**：{f['exec_basis'].get('conclusion')}｜{'、'.join(f'`{a}`' for a in f['exec_basis'].get('articles', [])) or '（無）'}",
                f"   - **查核代理依據**：{f['verify_basis'].get('verdict')}｜{'、'.join(f'`{a}`' for a in f['verify_basis'].get('articles', [])) or '（無）'}",
                f"   - **綜合理由**：{f.get('reason', '')}",
            ]
            continue

        if rnd != current_round:
            current_round = rnd
            rnd_title = f"## 第 {rnd} 輪" + ("（退回重做，對應第六節第 3 項）" if rnd and rnd >= 2 else "（初審與獨立查核）")
            lines += [rnd_title, ""]

        if step.get("error"):
            seq += 1
            lines.append(f"{seq}. **〔程式｜例外攔截〕** 節點 `{node}` 發生錯誤：`{step['error']}` → 改走降級輸出。")
            continue

        if node == "execution_agent":
            seq += 1
            ret_ids = step.get("retrieved_ids", [])
            lines += [
                f"{seq}. **〔程式｜執行代理語意檢索 `{step.get('retriever', 'semantic')}`〕**",
                f"   - 取回法規片段（{len(ret_ids)} 筆）：`{', '.join(ret_ids[:8])}`" + (" …" if len(ret_ids) > 8 else ""),
            ]
            seq += 1
            o = step["output"]
            rec = _match_llm_call(llm_calls, role_cursor, "execution_agent")
            lines += [
                f"{seq}. **〔執行代理｜初審／重審〕**{_cost_tag(rec)}",
                f"   - 結論：**{o.get('conclusion')}**",
                f"   - 依據條號：{'、'.join(f'`{a}`' for a in o.get('articles', [])) or '（無）'}",
                f"   - 引用段落：{'、'.join(f'`{p}`' for p in o.get('paragraph_ids', [])) or '（無）'}（引文代號：`{', '.join(o.get('quote_ids', []))}`）",
                f"   - 理由：{o.get('reason', '')}",
            ]

        elif node == "verification_query":
            seq += 1
            rec = _match_llm_call(llm_calls, role_cursor, "verification_query")
            note = "未見執行代理結論、條號與原文，獨立自產" if rnd == 1 else "依裁決代理爭點改寫新查詢"
            lines += [
                f"{seq}. **〔查核代理｜第 1 段：自產查詢原文（{note}）〕**{_cost_tag(rec)} *(對應第六節第 1 項)*",
            ]
            qs = step.get("queries", [])
            for q in qs:
                lines.append(f"   - 查詢原文：「{q}」")

            seq += 1
            lines += [
                f"{seq}. **〔程式｜查核獨立檢索 `{step.get('retriever', 'bm25')}` ＋ 182 項代碼查表〕** *(對應第六節第 1 項)*",
            ]
            for q in qs:
                if vlog_idx < len(verify_logs):
                    lg = verify_logs[vlog_idx]
                    vlog_idx += 1
                    lines.append(f"   - 查詢「{lg['query']}」 → 取回證據 ID：`{', '.join(lg.get('ids', []))}`")
            bad = [c for c in step.get("code_checks", []) if not c.get("match")]
            if bad:
                bad_strs = [
                    f"`{c['code']}`（{c['stated_name']} ≠ 法定「{c['official_name']}」，建議改 `{c['suggested_code']}`，位於 `{c['paragraph_id']}`）"
                    for c in bad
                ]
                lines.append(f"   - 182 項代碼查表偵測不符（{len(bad)} 筆）：" + "；".join(bad_strs))
            else:
                lines.append(f"   - 182 項代碼查表：共檢核 {len(step.get('code_checks', []))} 筆，全數相符。")

        elif node == "verification_judge":
            seq += 1
            o = step["output"]
            rec = _match_llm_call(llm_calls, role_cursor, "verification_judge")
            lines += [
                f"{seq}. **〔查核代理｜第 2 段：獨立比對判定〕**{_cost_tag(rec)} *(對應第六節第 2 項)*",
                f"   - 判定結果：**{o.get('verdict')}**（依據存在：`{o.get('basis_found')}`；支持結論：`{o.get('basis_supports')}`）",
                f"   - 查核認定條號：{'、'.join(f'`{a}`' for a in o.get('articles', [])) or '（無）'}",
                f"   - 引用之獨立證據 ID：`{', '.join(o.get('evidence_ids', []))}`",
                f"   - 查核爭點（defects）：{'；'.join(o.get('defects', [])) or '（無）'}",
                f"   - 理由：{o.get('reason', '')}",
            ]

        elif node == "adjudicator_select":
            seq += 1
            o = step["output"]
            rec = _match_llm_call(llm_calls, role_cursor, "adjudicator_select")
            lines += [
                f"{seq}. **〔裁決代理｜第 1 段：自主選擇查核工具（無原文視野）〕**{_cost_tag(rec)}",
                f"   - 選擇查核條號：`{o.get('check_article', [])}`；選擇查核引文代號：`{o.get('check_quote', [])}`",
            ]
            seq += 1
            t_res = step.get("tool_results", [])
            t_summary = "、".join(f"`{r['tool']}({r['arg']}) → {r['result']}`" for r in t_res) or "（無）"
            lines += [
                f"{seq}. **〔程式｜執行裁決工具（僅回 True/False）〕**",
                f"   - 工具結果：{t_summary}",
            ]

        elif node == "adjudicator_decide":
            seq += 1
            o = step["output"]
            rec = _match_llm_call(llm_calls, role_cursor, "adjudicator_decide")
            lines += [
                f"{seq}. **〔裁決代理｜第 2 段：判斷與路由決策〕**{_cost_tag(rec)}",
                f"   - 雙方一致：`{o.get('consistent')}`｜較站得住：`{o.get('stronger_side')}`｜決定下一步 **`next = {o.get('next')}`**",
                f"   - 裁決依據條號：{'、'.join(f'`{a}`' for a in o.get('basis_articles', [])) or '（無）'}",
                f"   - 理由：{o.get('reason', '')}",
            ]
            for q in o.get("questions") or []:
                arts = "、".join(q.get("articles", [])) or "無"
                lines.append(f"   - 給 `{q.get('to', 'both')}` 的第 2 輪查證問題：{q.get('question', '')}（相關條號：{arts}）")

        elif node == "guard":
            seq += 1
            lines.append(
                f"{seq}. **〔程式｜安全護欄攔截〕** {step.get('override', '')} → 強制改派 `next = {step.get('next')}`。"
            )

        elif node == "round_2":
            seq += 1
            lines.append(
                f"{seq}. **〔程式｜流程控制〕** 依裁決代理路由結果，啟動第 2 輪退回重查（點名重跑：`{step.get('rerun')}`）。"
            )

    if result.get("overrides"):
        lines += ["", "### 程式安全護欄覆寫紀錄", ""]
        for ov in result["overrides"]:
            lines.append(f"- **〔程式｜gate 護欄〕** {ov}")

    return "\n".join(lines) + "\n"


def save_execution_log_md(
    result: dict,
    out_dir: str | Path | None = None,
    filename: str | None = None,
) -> str:
    """將執行紀錄 Markdown 存檔並回傳相對路徑。"""
    md_text = export_execution_log_md(result)
    target_dir = Path(out_dir) if out_dir else (ROOT / "outputs")
    target_dir.mkdir(parents=True, exist_ok=True)
    fname = filename or f"執行紀錄_第3組_{result.get('case', 'case')}_{result.get('backend', 'run')}.md"
    path = target_dir / fname
    path.write_text(md_text, encoding="utf-8")
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def lookup_evidence_text(evidence_id: str, corpus: Corpus) -> str:
    """12/30 現場驗收專用：輸入任一證據 ID（條款段落、法規條號、項款或代碼表），1 秒回傳完整原文。"""
    eid = (evidence_id or "").strip()
    if not eid:
        return "請輸入證據 ID（例如：文件D-隱私-§2、文件D-隱私-§11.1、個資法-第8條-1-2、特定目的-088）。"

    ch = corpus.chunk_by_id(eid)
    if ch is not None:
        return f"=== 證據原文：[{ch.id}]（來源：{ch.source}）===\n{ch.full_text()}"

    norm = normalize_article_ref(eid)
    if norm:
        base, item, clause = split_article_ref(norm)
        art = corpus.articles.get(base)
        if art is not None:
            header = f"=== 法規原文：[{norm}]（對應條文：{art.id}）==="
            if clause is not None:
                c_txt = art.items.get(item or 1, {}).get(clause)
                if c_txt:
                    return f"{header}\n（第 {item or 1} 項第 {clause} 款）{c_txt}\n\n--- 完整條文 ---\n{art.text}"
            elif item is not None and item in art.item_text:
                return f"{header}\n（第 {item} 項）{art.item_text[item]}\n\n--- 完整條文 ---\n{art.text}"
            return f"{header}\n{art.text}"

    return f"找不到證據 ID「{eid}」。請確認拼字，或從上方執行紀錄的證據 ID 清單中複製貼上。"
