"""自動產出老師《期末報告說明》第六節要求之執行紀錄（Markdown）與現場證據原文快查。

設計原則：
- 100% 由程式從真實執行結果（JSON 軌跡）自動轉換，絕不手寫或補造欄位。
- 每一步皆明確標示 actor（執行代理／查核代理／裁決代理／程式〔檢索／工具／流程控制〕），
  清楚區分代理判斷與程式控制。
- 完整呈現第六節 4 件事：① 查核代理自產查詢原文與取回證據 ID；② 查核代理同意或不同意與理由；
  ③ 退回重做第 2 輪內容；④ 最終結論、依據、信心值與成本統計（呼叫次數、秒數、Token）。
"""

from __future__ import annotations

import html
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
    if filename:
        fname = filename
    elif result.get("mode") == "only_execution":
        fname = f"執行紀錄_第3組_{result.get('case', 'case')}_only_exec_{result.get('backend', 'run')}.md"
    else:
        fname = f"執行紀錄_第3組_{result.get('case', 'case')}_{result.get('backend', 'run')}.md"
    path = target_dir / fname
    path.write_text(md_text, encoding="utf-8")
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def lookup_evidence_text(evidence_id: str, corpus: Corpus, result: dict | None = None) -> str:
    """12/30 現場驗收專用：輸入任一證據 ID（條款段落、法規條號、純代碼 088/C001 或引文 Q1），1 秒回傳原文。"""
    from .corpus import cn_to_int

    eid = (evidence_id or "").strip().strip("`'\"[]「」『』()（）、，, ")
    if not eid:
        return "請輸入證據 ID（例如：文件D-隱私-§2、文件D-隱私-§11.1、個資法-第8條-1-2、特定目的-088、088 或 Q1）。"

    # 支援直接查詢引文代號（Q1、Q2...）
    if result and eid.upper().startswith("Q") and eid[1:].isdigit():
        qb = result.get("quotebook") or {}
        q = qb.get(eid.upper())
        if q:
            pid = q.get("paragraph_id", "")
            ch = corpus.chunk_by_id(pid)
            para = ch.full_text() if ch else "（找不到對應段落原文）"
            return f"=== 引文代號：[{eid.upper()}]（標註段落：{pid}）===\n引文內容：{q.get('text', '')}\n\n--- 所屬段落全文 ---\n{para}"

    # 支援直接貼純三位數代碼（如 088、147、○八八）或純個資類別碼（C001）
    if len(eid) == 3:
        num = cn_to_int(eid)
        if num is not None:
            ch_code = corpus.chunk_by_id(f"特定目的-{num:03d}")
            if ch_code is not None:
                return f"=== 法定特定目的代碼：[{ch_code.id}]（來源：{ch_code.source}）===\n{ch_code.full_text()}"
    if eid.upper().startswith("C") and eid[1:].isdigit():
        ch_cat = corpus.chunk_by_id(f"個資類別-{eid.upper()}")
        if ch_cat is not None:
            return f"=== 法定個資類別代碼：[{ch_cat.id}]（來源：{ch_cat.source}）===\n{ch_cat.full_text()}"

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


def _build_sequence_events(result: dict) -> list[dict]:
    """將軌跡轉成 5 泳道時序事件：exec / prog / verify / corpus / adj。"""
    events: list[dict] = []
    seq = 0
    for step in result.get("trace", []):
        node = step.get("node")
        rnd = step.get("round")
        if step.get("error"):
            seq += 1
            events.append({"seq": seq, "round": rnd, "kind": "box", "lane": "prog", "color": "#DC2626",
                           "text": f"節點 {node} 異常 → 改走保守降級輸出"})
            continue
        if node == "execution_agent":
            seq += 1
            events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "exec", "dst": "corpus", "color": "#2563EB",
                           "text": f"語意檢索（{step.get('retriever', 'semantic')}）→ 取回 {len(step.get('retrieved_ids', []))} 筆法規片段"})
            seq += 1
            o = step["output"]
            arts = "、".join(o.get("articles", [])[:2])
            events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "exec", "dst": "prog", "color": "#1E293B",
                           "text": f"判定「{o.get('conclusion')}」（{arts}），引文 {o.get('quote_ids', [])}"})
        elif node == "verification_query":
            seq += 1
            qs = step.get("queries", [])
            tag = "盲測獨立自產" if rnd == 1 else "依爭點改寫"
            events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "verify", "dst": "corpus", "color": "#0D9488",
                           "text": f"{tag} {len(qs)} 筆查詢（BM25 獨立檢索）"})
            bad = [c for c in step.get("code_checks", []) if not c.get("match")]
            seq += 1
            verb = "取回" if rnd == 1 else "累積"
            if bad:
                codes = "、".join(sorted({c["code"] for c in bad}))
                events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "corpus", "dst": "verify", "color": "#DC2626",
                               "dashed": True, "text": f"{verb} {len(step.get('evidence_ids', []))} 筆證據＋代碼查表 {len(bad)} 筆錯置（{codes}）"})
            else:
                events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "corpus", "dst": "verify", "color": "#0D9488",
                               "dashed": True, "text": f"{verb} {len(step.get('evidence_ids', []))} 筆證據＋代碼查表全數相符"})
        elif node == "verification_judge":
            seq += 1
            o = step["output"]
            col = "#DC2626" if o.get("verdict") == "不成立" else "#16A34A"
            arts = "、".join(o.get("articles", [])[:2])
            events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "verify", "dst": "prog", "color": col,
                           "text": f"獨立比對判定「{o.get('verdict')}」（{arts}），爭點 {len(o.get('defects', []))} 項"})
        elif node == "adjudicator_select":
            seq += 1
            o = step["output"]
            a_cnt = len(o.get("check_article", []))
            q_cnt = len(o.get("check_quote", []))
            events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "adj", "dst": "prog", "color": "#7C3AED",
                           "text": f"自主選工具（條號 {a_cnt} 項、引文代號 {q_cnt} 項）"})
            seq += 1
            t_res = step.get("tool_results", [])
            ok_cnt = sum(1 for r in t_res if r.get("result"))
            events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "prog", "dst": "adj", "color": "#7C3AED",
                           "dashed": True, "text": f"程式執行工具回傳：True={ok_cnt}／False={len(t_res) - ok_cnt}"})
        elif node == "adjudicator_decide":
            seq += 1
            o = step["output"]
            nxt = o.get("next")
            col = "#EA580C" if nxt != "end" else "#7C3AED"
            events.append({"seq": seq, "round": rnd, "kind": "arrow", "src": "adj", "dst": "prog", "color": col,
                           "text": f"consistent={o.get('consistent')} → 路由決策 next={nxt}"})
        elif node == "guard":
            seq += 1
            events.append({"seq": seq, "round": rnd, "kind": "box", "lane": "prog", "color": "#D97706",
                           "text": f"安全護欄攔截：{step.get('override', '')[:32]} → {step.get('next')}"})
        elif node == "round_2":
            seq += 1
            events.append({"seq": seq, "round": rnd, "kind": "box", "lane": "prog", "color": "#EA580C",
                           "text": f"程式流程控制：觸發第 2 輪退回重做（點名：{step.get('rerun')}）"})
        elif node == "finalize":
            f = step["final"]
            seq += 1
            events.append({"seq": seq, "round": rnd, "kind": "box", "lane": "prog", "color": "#0F172A",
                           "text": f"最終結論：{f['conclusion']}（信心值：{f['confidence']}｜路徑：{f['path']}）"})
    return events


def export_sequence_svg(result: dict) -> str:
    """由執行結果 JSON 自動繪製 5 泳道 Sequence Diagram 對話時序圖（純標準庫 SVG）。"""
    events = _build_sequence_events(result)
    lanes = [
        ("exec", "執行代理", "語意檢索初審", 110, "#2563EB"),
        ("prog", "程式（流程／工具）", "隔離・護欄・路由", 330, "#475569"),
        ("verify", "查核代理", "獨立自產查詢", 550, "#0D9488"),
        ("corpus", "語料與代碼表", "法規・BM25・182碼", 770, "#0284C7"),
        ("adj", "裁決代理", "無原文視野", 970, "#7C3AED"),
    ]
    lane_x = {k: x for k, _, _, x, _ in lanes}

    W = 1080
    top_y = 92
    row_h = 50
    round_h = 34

    # 計算總高度
    y = top_y + 18
    last_rnd = None
    positions: list[tuple[str, int, dict | int]] = []
    for ev in events:
        r = ev["round"]
        is_final = ev["text"].startswith("最終結論")
        if is_final:
            positions.append(("divider", y, "最終結論"))
            y += round_h
        elif r != last_rnd:
            last_rnd = r
            lbl = f"第 {r} 輪" + ("（退回重做）" if r and r >= 2 else "（初審與查核）")
            positions.append(("divider", y, lbl))
            y += round_h
        positions.append(("event", y + 18, ev))
        y += row_h
    H = y + 48

    f = result["final"]
    tok = result.get("tokens") or {}
    tok_str = (
        f"｜合計 {tok['total_tokens']:,} tokens（入 {tok['input_tokens']:,}／出 {tok['output_tokens']:,}）"
        if tok.get("total_tokens") is not None
        else ""
    )
    subtitle = (
        f"案例：{result.get('case')}｜模型：{', '.join(result.get('models', []))}｜"
        f"主呼叫 {result.get('calls', {}).get('main', 0)} 次／重試 {result.get('calls', {}).get('retries', 0)} 次｜"
        f"{result.get('seconds', 0)} 秒{tok_str}"
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'style="font-family:\'Microsoft JhengHei\',\'Noto Sans TC\',sans-serif;background:#FFFFFF">',
        "<defs>",
    ]
    for cid, col in [
        ("ink", "#1E293B"), ("blue", "#2563EB"), ("teal", "#0D9488"),
        ("red", "#DC2626"), ("green", "#16A34A"), ("violet", "#7C3AED"), ("orange", "#EA580C"),
    ]:
        parts.append(
            f'<marker id="arr-{cid}" viewBox="0 0 10 7" refX="9" refY="3.5" markerWidth="9" markerHeight="6" orient="auto">'
            f'<path d="M0 0 L10 3.5 L0 7 Z" fill="{col}"/></marker>'
        )
    parts.append("</defs>")
    col_to_id = {
        "#1E293B": "ink", "#2563EB": "blue", "#0D9488": "teal",
        "#DC2626": "red", "#16A34A": "green", "#7C3AED": "violet", "#EA580C": "orange",
    }

    # 標題
    parts.append(f'<text x="{W // 2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0F172A">第 3 組執行紀錄對話時序圖（Sequence Diagram）</text>')
    parts.append(f'<text x="{W // 2}" y="48" text-anchor="middle" font-size="12" fill="#475569">{html.escape(subtitle)}</text>')

    # 5 泳道表頭與虛線生命線
    for _, name, sub, lx, col in lanes:
        parts.append(f'<rect x="{lx - 78}" y="60" width="156" height="42" rx="8" fill="#F8FAFC" stroke="{col}" stroke-width="1.8"/>')
        parts.append(f'<text x="{lx}" y="78" text-anchor="middle" font-size="13" font-weight="700" fill="#0F172A">{html.escape(name)}</text>')
        parts.append(f'<text x="{lx}" y="95" text-anchor="middle" font-size="10.5" fill="#64748B">{html.escape(sub)}</text>')
        parts.append(f'<line x1="{lx}" y1="102" x2="{lx}" y2="{H - 28}" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="5 4"/>')

    # 分隔線與事件
    for kind, py, payload in positions:
        if kind == "divider":
            lbl = str(payload)
            parts.append(f'<line x1="20" y1="{py}" x2="{W - 20}" y2="{py}" stroke="#E2E8F0" stroke-width="1.2"/>')
            bw = max(92, len(lbl) * 14 + 22)
            parts.append(f'<rect x="22" y="{py - 12}" width="{bw}" height="24" rx="12" fill="#EFF6FF" stroke="#93C5FD"/>')
            parts.append(f'<text x="{22 + bw // 2}" y="{py + 4}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1D4ED8">{html.escape(lbl)}</text>')
            continue

        ev = payload
        col = ev["color"]
        if ev["kind"] == "arrow":
            x1, x2 = lane_x[ev["src"]], lane_x[ev["dst"]]
            mid = (x1 + x2) // 2
            dash = ' stroke-dasharray="6 4"' if ev.get("dashed") else ""
            mid_id = col_to_id.get(col, "ink")
            x2_adj = x2 - 8 if x2 > x1 else x2 + 8
            parts.append(f'<line x1="{x1}" y1="{py}" x2="{x2_adj}" y2="{py}" stroke="{col}" stroke-width="2"{dash} marker-end="url(#arr-{mid_id})"/>')
            parts.append(f'<circle cx="{x1}" cy="{py}" r="10" fill="{col}"/>')
            parts.append(f'<text x="{x1}" y="{py + 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">{ev["seq"]}</text>')
            parts.append(f'<text x="{mid}" y="{py - 8}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{col}">{html.escape(ev["text"])}</text>')
        else:
            cx = lane_x[ev["lane"]]
            bw = min(680, max(320, len(ev["text"]) * 12 + 44))
            bx0 = max(24, min(W - bw - 24, cx - bw // 2))
            parts.append(f'<rect x="{bx0}" y="{py - 15}" width="{bw}" height="30" rx="7" fill="#FFFBEB" stroke="{col}" stroke-width="1.6"/>')
            parts.append(f'<circle cx="{bx0}" cy="{py}" r="10" fill="{col}"/>')
            parts.append(f'<text x="{bx0}" y="{py + 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">{ev["seq"]}</text>')
            parts.append(f'<text x="{bx0 + bw // 2 + 6}" y="{py + 4}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{col}">{html.escape(ev["text"])}</text>')

    # 頁尾圖例
    parts.append(
        f'<text x="{W // 2}" y="{H - 10}" text-anchor="middle" font-size="11" fill="#64748B">'
        '圖例：圓圈數字為程式執行序號｜紅色＝查核不同意／代碼錯置｜橘色＝退回第 2 輪與護欄｜紫色＝裁決代理工具與路由決策'
        "</text>"
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def save_sequence_svg(
    result: dict,
    out_dir: str | Path | None = None,
    filename: str | None = None,
) -> str:
    """將自動繪製之 Sequence Diagram SVG 存檔並回傳相對路徑。"""
    svg_text = export_sequence_svg(result)
    target_dir = Path(out_dir) if out_dir else (ROOT / "outputs")
    target_dir.mkdir(parents=True, exist_ok=True)
    fname = filename or f"執行紀錄_第3組_{result.get('case', 'case')}_{result.get('backend', 'run')}_時序圖.svg"
    path = target_dir / fname
    path.write_text(svg_text, encoding="utf-8")
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
