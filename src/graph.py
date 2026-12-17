"""LangGraph 流程（CLAUDE.md §3.1、§5.4、§7）。

  START → execution_agent → verification_query → verification_judge
        → adjudicator_select → adjudicator_decide → (依裁決的 next 路由)
            end                → finalize
            第 2 輪仍不一致     → finalize（程式強制：需人工覆核）
            execution_agent    → round_2 → execution_agent → verification_judge → …
            verification_agent → round_2 → verification_query → verification_judge → …
            both               → round_2 → execution_agent → verification_query → …

程式只保留：最多 2 輪、非法 next 的防護、「採信一方」的條件（工具確認另一方不實）、
信心值依路徑給、出錯時降級輸出。其餘判斷都由裁決代理（LLM）做。
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import agents
from .agents import Ctx, new_state
from .corpus import ROOT, Corpus, load_corpus, normalize_article_ref, resolve_case
from .llm import AgentFailure, Backend, BudgetExceeded, CallBudget, LLMError, get_backend
from .retrievers import make_exec_retriever, make_verify_retriever

MAX_ROUNDS = 2
# 軌跡輸出位置；環境變數 TRACE_DIR 可覆寫（例如 Colab 寫不進雲端硬碟時改寫到 /content/outputs）
OUTPUT_DIR = Path(os.environ.get("TRACE_DIR", ROOT / "outputs"))


class GState(TypedDict, total=False):
    case_key: str
    round: int
    exec: dict
    verify: dict
    adj: dict
    questions: dict
    next: Any
    final: Any
    rerun: Any
    error: Any
    overrides: list
    route: Any


# ---------------------------------------------------------------------------
# 節點包裝：出錯時記錄錯誤，流程改走降級輸出（不拋錯中斷）
# ---------------------------------------------------------------------------

def _wrap(fn, ctx: Ctx):
    def node(state: GState) -> GState:
        if state.get("error"):
            return state
        try:
            return fn(state, ctx)
        except (AgentFailure, BudgetExceeded, LLMError) as e:
            state["error"] = f"{type(e).__name__}：{e}"
            ctx.log(fn.__name__, state.get("round", 0), error=state["error"])
            return state
    node.__name__ = fn.__name__
    return node


def _ok_or_finalize(target: str):
    return lambda state: "finalize" if state.get("error") else target


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------

def _tool_confirmed_false(state: dict) -> bool:
    return any(r["result"] is False for r in state["adj"].get("tool_results", []))


def gate(state: GState, ctx: Ctx) -> GState:
    """裁決後的程式關卡（是節點不是條件函式，因為 LangGraph 的條件函式不能改 State）。

    只做 CLAUDE.md §5.4 允許的事：輪數上限、非法 next、「採信一方」的條件。結果寫進 state["route"]。
    """
    state["route"] = _decide_route(state, ctx)
    return state


def _decide_route(state: GState, ctx: Ctx) -> str:
    if state.get("error"):
        return "finalize"
    adj = state["adj"]["current"]
    nxt = state.get("next")
    if nxt not in agents.NEXTS:                       # 非法 next → 視為需人工覆核
        state.setdefault("overrides", []).append(f"非法 next：{nxt}，轉人工覆核")
        state["next"] = "escalate"
        return "finalize"
    if nxt == "end":
        if not adj.get("consistent") and not _tool_confirmed_false(state):
            # 老師條件三「不得逕行採信其中一方」：沒有工具確認另一方不實，就不能直接採信
            msg = "裁決要直接採信一方，但沒有工具確認另一方引用不實"
            if state["round"] < MAX_ROUNDS:
                state.setdefault("overrides", []).append(msg + "→ 改為雙方重查")
                state["next"] = "both"
                ctx.log("guard", state["round"], override=msg, next="both")
            else:
                state.setdefault("overrides", []).append(msg + "→ 轉人工覆核")
                state["next"] = "escalate"
                return "finalize"
        else:
            return "finalize"
    if state["round"] >= MAX_ROUNDS:                   # 第 2 輪後仍要重查 → 程式強制轉人工覆核
        state["next"] = "escalate"
        return "finalize"
    return "round_2"


def round_2(state: GState, ctx: Ctx) -> GState:
    state["round"] = state["round"] + 1
    state["rerun"] = state["next"]
    ctx.log("round_2", state["round"], rerun=state["rerun"])
    return state


def route_round_2(state: GState) -> str:
    return "verification_query" if state["rerun"] == "verification_agent" else "execution_agent"


def route_after_execution(state: GState) -> str:
    if state.get("error"):
        return "finalize"
    # 第 2 輪只退回執行：查核不重新檢索，直接用原本的證據比對執行的新結論
    return "verification_judge" if state.get("rerun") == "execution_agent" else "verification_query"


# ---------------------------------------------------------------------------
# 最終輸出與信心值（CLAUDE.md §7.2、§7.3、§7.4）
# ---------------------------------------------------------------------------

def _norm_list(arts) -> list[str]:
    out = []
    for a in arts or []:
        n = normalize_article_ref(str(a)) or str(a)
        if n not in out:
            out.append(n)
    return out


def _basis(state: dict) -> tuple[dict, dict]:
    ex = state["exec"].get("current") or {}
    v = state["verify"].get("current") or {}
    exec_basis = {"conclusion": ex.get("conclusion"), "articles": _norm_list(ex.get("articles")),
                  "paragraph_ids": ex.get("paragraph_ids", [])}
    verify_basis = {"verdict": v.get("verdict"), "articles": _norm_list(v.get("articles")),
                    "evidence_ids": v.get("evidence_ids", []), "defects": v.get("defects", [])}
    return exec_basis, verify_basis


def finalize(state: GState, ctx: Ctx) -> GState:
    exec_basis, verify_basis = _basis(state)
    adj = state["adj"].get("current") or {}
    case_ids = lambda ids: [i for i in ids if i.startswith("文件")]
    disputed_default = sorted(set(case_ids(exec_basis["paragraph_ids"]) + case_ids(verify_basis["evidence_ids"])))

    if state.get("error"):
        path, confidence = "degraded", "低"
        conclusion = "需人工覆核"
        articles = _norm_list(exec_basis["articles"] + verify_basis["articles"])
        disputed, reason = disputed_default, f"流程中斷，改為降級輸出：{state['error']}"
    elif state.get("next") == "escalate":
        path, confidence = "escalated", "中"
        conclusion = "需人工覆核"
        articles = _norm_list(adj.get("basis_articles", []) + verify_basis["articles"] + exec_basis["articles"])
        disputed = disputed_default
        reason = "兩輪後雙方仍不一致，依規定轉人工覆核" + (f"；{'；'.join(state['overrides'])}" if state.get("overrides") else "")
    else:
        f = adj.get("final") or {}
        conclusion = f.get("conclusion", "需人工覆核")
        articles = _norm_list(f.get("articles") or adj.get("basis_articles"))
        disputed = f.get("disputed_paragraph_ids") or disputed_default
        reason = adj.get("reason", "")
        if adj.get("consistent"):
            if state["round"] == 1:
                path = "round1_agree"
                confidence = "高" if conclusion in {"合規", "不合規"} else "中"
            else:
                path, confidence = "round2_agree", "中"
        else:
            path, confidence = "adopt_side", "中"

    state["final"] = {
        "case": ctx.case.key,
        "conclusion": conclusion,
        "articles": articles,
        "disputed_paragraph_ids": disputed,
        "confidence": confidence,
        "path": path,
        "rounds": state["round"],
        "exec_basis": exec_basis,
        "verify_basis": verify_basis,
        "adjudicator_basis_articles": _norm_list(adj.get("basis_articles")),
        "reason": reason,
    }
    ctx.log("finalize", state["round"], final=state["final"])
    return state


# ---------------------------------------------------------------------------
# 建圖與執行
# ---------------------------------------------------------------------------

def build_graph(ctx: Ctx):
    g = StateGraph(GState)
    g.add_node("execution_agent", _wrap(agents.execution_agent, ctx))
    g.add_node("verification_query", _wrap(agents.verification_query, ctx))
    g.add_node("verification_judge", _wrap(agents.verification_judge, ctx))
    g.add_node("adjudicator_select", _wrap(agents.adjudicator_select, ctx))
    g.add_node("adjudicator", _wrap(agents.adjudicator_decide, ctx))   # 路由點名的節點名稱
    g.add_node("round_2", lambda s: round_2(s, ctx))
    g.add_node("finalize", lambda s: finalize(s, ctx))

    g.add_edge(START, "execution_agent")
    g.add_conditional_edges("execution_agent", route_after_execution,
                            ["verification_query", "verification_judge", "finalize"])
    g.add_conditional_edges("verification_query", _ok_or_finalize("verification_judge"),
                            ["verification_judge", "finalize"])
    g.add_conditional_edges("verification_judge", _ok_or_finalize("adjudicator_select"),
                            ["adjudicator_select", "finalize"])
    g.add_conditional_edges("adjudicator_select", _ok_or_finalize("adjudicator"),
                            ["adjudicator", "finalize"])
    g.add_node("gate", lambda s: gate(s, ctx))
    g.add_conditional_edges("adjudicator", _ok_or_finalize("gate"), ["gate", "finalize"])
    g.add_conditional_edges("gate", lambda s: s["route"], ["round_2", "finalize"])
    g.add_conditional_edges("round_2", route_round_2, ["execution_agent", "verification_query"])
    g.add_edge("finalize", END)
    return g.compile()


def make_ctx(case: str, backend: Backend | str | None = None, corpus: Corpus | None = None,
             exec_retriever: str = "semantic") -> Ctx:
    corpus = corpus or load_corpus()
    doc = resolve_case(case, corpus.cases)
    be = backend if isinstance(backend, Backend) else get_backend(backend)
    return Ctx(corpus=corpus, case=doc, backend=be,
               exec_retriever=make_exec_retriever(corpus, doc.key, kind=exec_retriever),
               verify_retriever=make_verify_retriever(corpus, doc.key), budget=CallBudget())


def run_case(ctx: Ctx, save: bool = True, include_prompts: bool = False) -> dict:
    """跑一題，回傳完整結果（最終輸出＋軌跡），並寫成 outputs/trace_<案例>.json。"""
    t0 = time.time()
    app = build_graph(ctx)
    state = app.invoke(new_state(ctx.case), {"recursion_limit": 50})
    result = {
        "case": ctx.case.key,
        "case_file": ctx.case.path.name,
        "backend": ctx.backend.name,
        "models": sorted({getattr(ctx.backend, "last_model", None) or getattr(ctx.backend, "model", None)
                          or getattr(ctx.backend, "model_id", None) or ctx.backend.name}),
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
        "final": state["final"],
        "calls": ctx.budget.summary(),
        "tokens": ctx.backend.usage_summary(),
        "overrides": state.get("overrides", []),
        "trace": ctx.trace,
        "retriever_logs": {"execution_agent": ctx.exec_retriever.log,
                           "verification_agent": ctx.verify_retriever.log},
        "quotebook": ctx.quotebook.to_dict(),
        "llm_calls": [{k: v for k, v in h.items() if include_prompts or k != "prompt"}
                      for h in ctx.backend.history],
    }
    if save:
        name = f"trace_{ctx.case.key}_{ctx.backend.name}.json"
        text = json.dumps(result, ensure_ascii=False, indent=2)
        for out_dir in (OUTPUT_DIR, Path.cwd() / "outputs_local"):
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / name
                path.write_text(text, encoding="utf-8")
                result["trace_file"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                break
            except OSError as e:   # 寫不進去就換下一個位置，不中斷
                print(f"（軌跡寫入 {out_dir} 失敗：{e}，改寫到其他位置）")
        try:
            from .execution_log import save_execution_log_md, save_sequence_svg
            result["execution_log_file"] = save_execution_log_md(result, out_dir=OUTPUT_DIR)
            result["sequence_svg_file"] = save_sequence_svg(result, out_dir=OUTPUT_DIR)
        except OSError:
            pass
    return result


def run_only_execution(ctx: Ctx, save: bool = True) -> dict:
    """只跑執行代理（不經查核與裁決），供 1/13 成果報告 §7 三種情境雙跑法對照實驗使用。"""
    t0 = time.time()
    state = new_state(ctx.case)
    try:
        agents.execution_agent(state, ctx)
        ex = state["exec"]["current"]
        exec_basis = {
            "conclusion": ex.get("conclusion"),
            "articles": _norm_list(ex.get("articles")),
            "paragraph_ids": ex.get("paragraph_ids", []),
        }
        final = {
            "case": ctx.case.key,
            "conclusion": ex.get("conclusion", "需人工覆核"),
            "articles": exec_basis["articles"],
            "disputed_paragraph_ids": [p for p in exec_basis["paragraph_ids"] if p.startswith("文件")],
            "confidence": "無（僅執行代理）",
            "path": "only_execution",
            "rounds": 1,
            "exec_basis": exec_basis,
            "verify_basis": {"verdict": None, "articles": [], "evidence_ids": [], "defects": []},
            "adjudicator_basis_articles": [],
            "reason": ex.get("reason", ""),
        }
    except (AgentFailure, BudgetExceeded, LLMError) as e:
        final = {
            "case": ctx.case.key,
            "conclusion": "需人工覆核",
            "articles": [],
            "disputed_paragraph_ids": [],
            "confidence": "低",
            "path": "degraded",
            "rounds": 1,
            "exec_basis": {"conclusion": None, "articles": [], "paragraph_ids": []},
            "verify_basis": {"verdict": None, "articles": [], "evidence_ids": [], "defects": []},
            "adjudicator_basis_articles": [],
            "reason": f"僅執行代理流程中斷：{type(e).__name__}：{e}",
        }
    ctx.log("finalize", 1, final=final)
    result = {
        "case": ctx.case.key,
        "case_file": ctx.case.path.name,
        "backend": ctx.backend.name,
        "mode": "only_execution",
        "models": sorted({getattr(ctx.backend, "last_model", None) or getattr(ctx.backend, "model", None)
                          or getattr(ctx.backend, "model_id", None) or ctx.backend.name}),
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
        "final": final,
        "calls": ctx.budget.summary(),
        "tokens": ctx.backend.usage_summary(),
        "overrides": [],
        "trace": ctx.trace,
        "retriever_logs": {"execution_agent": ctx.exec_retriever.log, "verification_agent": []},
        "quotebook": ctx.quotebook.to_dict(),
        "llm_calls": [{k: v for k, v in h.items() if k != "prompt"} for h in ctx.backend.history],
    }
    if save:
        name = f"trace_{ctx.case.key}_only_exec_{ctx.backend.name}.json"
        text = json.dumps(result, ensure_ascii=False, indent=2)
        for out_dir in (OUTPUT_DIR, Path.cwd() / "outputs_local"):
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / name
                path.write_text(text, encoding="utf-8")
                result["trace_file"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                break
            except OSError:
                continue
        try:
            from .execution_log import save_execution_log_md
            result["execution_log_file"] = save_execution_log_md(result, out_dir=OUTPUT_DIR)
        except OSError:
            pass
    return result
