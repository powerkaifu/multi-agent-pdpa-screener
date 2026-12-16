"""命令列執行：python run.py --case B --backend mock

--case      B、D，或段落 ID 前綴（例如 文件B-告知）
--backend   mock／qwen／gemini（預設讀環境變數 LLM_BACKEND，再預設 mock）
--retriever 執行代理的檢索器：semantic（正式）／bm25（沒有 sentence-transformers 時的本機測試）
"""

import argparse
import json

from pathlib import Path

from src.execution_log import save_execution_log_md
from src.graph import make_ctx, run_case, run_only_execution


def summarize(result: dict) -> str:
    f = result["final"]
    lines = [
        f"案例：{result['case']}（{result['case_file']}）　後端：{result['backend']} {result['models']}",
        f"結論：{f['conclusion']}　信心值：{f['confidence']}　路徑：{f['path']}　輪數：{f['rounds']}",
        f"依據條號：{'、'.join(f['articles']) or '（無）'}",
        f"爭議段落：{'、'.join(f['disputed_paragraph_ids']) or '（無）'}",
        f"執行依據：{f['exec_basis']['conclusion']}｜{'、'.join(f['exec_basis']['articles'])}",
        f"查核依據：{f['verify_basis']['verdict']}｜{'、'.join(f['verify_basis']['articles'])}",
        f"理由：{f['reason']}",
        f"呼叫次數：主 {result['calls']['main']}／重試 {result['calls']['retries']}　耗時 {result['seconds']} 秒"
        + (
            f"　Token：入 {result['tokens']['input_tokens']:,}／出 {result['tokens']['output_tokens']:,}／計 {result['tokens']['total_tokens']:,}"
            if (result.get("tokens") or {}).get("total_tokens") is not None
            else ""
        ),
        "",
        "【查核代理自己發出的查詢】",
    ]
    vq_steps = [s for s in result.get("trace", []) if s.get("node") == "verification_query" and s.get("queries")]
    log_iter = iter(result["retriever_logs"]["verification_agent"])
    if vq_steps:
        for s in vq_steps:
            tag = "第 1 輪（未見初審輸出，獨立自產）" if s.get("round") == 1 else f"第 {s.get('round')} 輪（依裁決爭點重查）"
            lines.append(f"  [{tag}]")
            for q in s["queries"]:
                lg = next(log_iter, {"query": q, "ids": []})
                lines.append(f"    - {lg['query']} → {', '.join(lg['ids'])}")
    else:
        for log in result["retriever_logs"]["verification_agent"]:
            lines.append(f"  - {log['query']} → {', '.join(log['ids'])}")
    lines.append("【裁決代理的工具呼叫】")
    for step in result["trace"]:
        for r in step.get("tool_results", []) or []:
            lines.append(f"  - 第 {step['round']} 輪 {r['tool']}({r['arg']}) → {r['result']}")
    if result.get("trace_file"):
        lines += ["", f"軌跡檔（JSON）：{result['trace_file']}"]
    if result.get("execution_log_file"):
        lines += [f"執行紀錄（Markdown）：{result['execution_log_file']}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="B")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--retriever", default="semantic", choices=["semantic", "bm25"])
    ap.add_argument("--only-exec", action="store_true", help="只跑執行代理（1/13 成果報告對照實驗用）")
    ap.add_argument("--export-log", default=None, help="將既有 JSON 軌跡轉出為第六節格式之 Markdown 執行紀錄")
    ap.add_argument("--json", action="store_true", help="輸出完整 JSON")
    args = ap.parse_args()
    if args.export_log:
        data = json.loads(Path(args.export_log).read_text(encoding="utf-8"))
        out_path = save_execution_log_md(data)
        print(f"已轉出執行紀錄：{out_path}")
        return
    ctx = make_ctx(args.case, args.backend, exec_retriever=args.retriever)
    result = run_only_execution(ctx) if args.only_exec else run_case(ctx)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else summarize(result))


if __name__ == "__main__":
    main()
